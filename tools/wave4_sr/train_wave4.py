"""RTX 5070 BF16 Wave 4 SR Training & Heavy-Teacher Distillation Pipeline.

Trains Hexagon-v79-native EcbRepConv (7-branch reparameterizable) SR architectures on curated
real-world Anime (ArtCNN lossless PNGs) and Manga (GANMA!/ComicWalker high-res PNGs) datasets
with hybrid lossless-HR supervision + frozen heavy-teacher (Real-CUGAN Conservative / APISR RRDB)
knowledge distillation + Charbonnier + Sobel/Laplacian Edge + 2D FFT Frequency losses + EMA.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Sequence

import numpy as np
from PIL import Image
from spandrel import ModelLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archs import Wave4ArchSpec, build_wave4_model, verify_collapse_exactness
from degradation import degrade_hr_to_lr, random_augment_pair, sample_informative_hr_crop

Image.MAX_IMAGE_PIXELS = None


# Silicon-verified SM8750 Hexagon v79 Pareto-optimal Wave 4 model specs
WAVE4_SPECS: dict[str, Wave4ArchSpec] = {
    "ehsr_v4_rgb_x2": Wave4ArchSpec(
        name="ehsr_v4_rgb_x2",
        family="s2d2_two_stage",
        channels=64,
        num_blocks=12,
        scale=2,
        in_ch=3,
        tile_size=384,
        use_residual_skip=True,
        mid_ch=32,
        refine_blocks=1,
    ),
    "ehsr_v4_rgb_x3": Wave4ArchSpec(
        name="ehsr_v4_rgb_x3",
        family="s2d2_two_stage",
        channels=64,
        num_blocks=10,
        scale=3,
        in_ch=3,
        tile_size=256,
        use_residual_skip=True,
        mid_ch=24,
        refine_blocks=1,
    ),
    "ehsr_v4_rgb_x4": Wave4ArchSpec(
        name="ehsr_v4_rgb_x4",
        family="s2d2_two_stage",
        channels=64,
        num_blocks=12,
        scale=4,
        in_ch=3,
        tile_size=256,
        use_residual_skip=True,
        mid_ch=32,
        refine_blocks=1,
    ),
    "ehsr_v4_luma_x2": Wave4ArchSpec(
        name="ehsr_v4_luma_x2",
        family="s2d2_two_stage",
        channels=64,
        num_blocks=10,
        scale=2,
        in_ch=1,
        tile_size=384,
        use_residual_skip=True,
        mid_ch=24,
        refine_blocks=1,
    ),
    "ehsr_v4_luma_x3": Wave4ArchSpec(
        name="ehsr_v4_luma_x3",
        family="s2d2_two_stage",
        channels=64,
        num_blocks=10,
        scale=3,
        in_ch=1,
        tile_size=256,
        use_residual_skip=True,
        mid_ch=24,
        refine_blocks=1,
    ),
    "ehsr_v4_luma_x4": Wave4ArchSpec(
        name="ehsr_v4_luma_x4",
        family="s2d2_two_stage",
        channels=64,
        num_blocks=10,
        scale=4,
        in_ch=1,
        tile_size=256,
        use_residual_skip=True,
        mid_ch=24,
        refine_blocks=1,
    ),
}

# Default heavy teacher checkpoints per scale (all cached locally in tools/export_sr_onnx/.cache_weights/)
TEACHER_WEIGHTS_DIR = Path("tools/export_sr_onnx/.cache_weights")
DEFAULT_TEACHERS = {
    2: TEACHER_WEIGHTS_DIR / "up2x-latest-conservative.pth",
    3: TEACHER_WEIGHTS_DIR / "up3x-latest-conservative.pth",
    4: TEACHER_WEIGHTS_DIR / "up4x-latest-conservative.pth",
}


class AnimeMangaPatchDataset(Dataset):
    """High-throughput real-world Anime & Manga SR patch dataset with worker-local decoded ring cache.

    Amortizes full-page 2K PNG decoding across 16 random informative crops per decoded page, keeping
    RTX 5070 BF16 Tensor Cores 100% saturated instead of stalling on CPU zlib decompression.
    """

    def __init__(
        self,
        image_paths: Sequence[Path],
        scale: int,
        lr_patch_size: int = 96,
        luma_only: bool = False,
        virtual_length: int = 100_000,
        seed: int = 42,
        ring_size: int = 24,
        crops_per_decode: int = 12,
    ) -> None:
        super().__init__()
        self.paths = list(image_paths)
        assert len(self.paths) > 0, "Empty training image list!"
        self.scale = int(scale)
        self.lr_size = int(lr_patch_size)
        self.hr_size = self.lr_size * self.scale
        self.luma_only = bool(luma_only)
        self.virtual_length = int(virtual_length)
        self.base_seed = int(seed)
        self.ring_size = int(ring_size)
        self.crops_per_decode = max(1, int(crops_per_decode))
        self._ring: list[Image.Image] = []
        self._ring_calls = 0

    def __len__(self) -> int:
        return self.virtual_length

    def _decode_random_image(self, rng: random.Random) -> Image.Image | None:
        for _ in range(5):
            path = self.paths[rng.randrange(len(self.paths))]
            try:
                with Image.open(path) as raw_im:
                    im = raw_im.convert("L" if self.luma_only else "RGB")
                    im.load()
                return im
            except Exception:
                continue
        return None

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = random.Random(self.base_seed + index * 1000003 + random.randint(0, 999999))
        if len(self._ring) < self.ring_size:
            im_new = self._decode_random_image(rng)
            if im_new is not None:
                self._ring.append(im_new)
        elif self._ring_calls % self.crops_per_decode == 0:
            im_new = self._decode_random_image(rng)
            if im_new is not None:
                slot = rng.randrange(len(self._ring))
                self._ring[slot] = im_new
        self._ring_calls += 1

        if self._ring:
            im = self._ring[rng.randrange(len(self._ring))]
            try:
                hr = sample_informative_hr_crop(im, self.hr_size, rng, max_tries=5)
                hr = random_augment_pair(hr, rng)
                lr = degrade_hr_to_lr(hr, self.scale, rng, luma_only=self.luma_only, mode="mixed")
                hr_np = np.asarray(hr, dtype=np.float32) * (1.0 / 255.0)
                lr_np = np.asarray(lr, dtype=np.float32) * (1.0 / 255.0)
                if self.luma_only:
                    hr_t = torch.from_numpy(hr_np).unsqueeze(0)
                    lr_t = torch.from_numpy(lr_np).unsqueeze(0)
                else:
                    hr_t = torch.from_numpy(hr_np).permute(2, 0, 1).contiguous()
                    lr_t = torch.from_numpy(lr_np).permute(2, 0, 1).contiguous()
                return lr_t, hr_t
            except Exception:
                pass
        ch = 1 if self.luma_only else 3
        return torch.zeros(ch, self.lr_size, self.lr_size), torch.zeros(ch, self.hr_size, self.hr_size)


class MultiModalSrLoss(nn.Module):
    """Charbonnier + Sobel/Laplacian High-Freq Edge + 2D FFT Amplitude loss."""

    def __init__(self, in_ch: int = 3) -> None:
        super().__init__()
        self.in_ch = in_ch
        kx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]) * 0.25
        ky = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) * 0.25
        kl = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) * 0.25
        self.register_buffer("kx", kx.view(1, 1, 3, 3).repeat(in_ch, 1, 1, 1))
        self.register_buffer("ky", ky.view(1, 1, 3, 3).repeat(in_ch, 1, 1, 1))
        self.register_buffer("kl", kl.view(1, 1, 3, 3).repeat(in_ch, 1, 1, 1))

    def charbonnier(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.sqrt(diff * diff + 1e-6).mean()

    def edge_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        c = self.in_ch
        gx_p = F.conv2d(pred, self.kx, padding=1, groups=c)
        gx_t = F.conv2d(target, self.kx, padding=1, groups=c)
        gy_p = F.conv2d(pred, self.ky, padding=1, groups=c)
        gy_t = F.conv2d(target, self.ky, padding=1, groups=c)
        gl_p = F.conv2d(pred, self.kl, padding=1, groups=c)
        gl_t = F.conv2d(target, self.kl, padding=1, groups=c)
        return (gx_p - gx_t).abs().mean() + (gy_p - gy_t).abs().mean() + 0.5 * (gl_p - gl_t).abs().mean()

    def fft_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        fp = torch.fft.rfft2(pred.float(), norm="ortho")
        ft = torch.fft.rfft2(target.float(), norm="ortho")
        return (fp.abs() - ft.abs()).abs().mean()

    def forward(
        self,
        pred: torch.Tensor,
        hr: torch.Tensor,
        teacher_out: torch.Tensor | None = None,
        distill_weight: float = 0.15,
    ) -> torch.Tensor:
        pred_f = pred.float()
        hr_f = hr.float()
        loss_hr = (
            self.charbonnier(pred_f, hr_f)
            + 0.15 * self.edge_loss(pred_f, hr_f)
            + 0.05 * self.fft_loss(pred_f, hr_f)
        )
        if teacher_out is not None and distill_weight > 0.0:
            t_f = teacher_out.float().clamp(0.0, 1.0)
            loss_t = self.charbonnier(pred_f, t_f) + 0.15 * self.edge_loss(pred_f, t_f)
            return (1.0 - distill_weight) * loss_hr + distill_weight * loss_t
        return loss_hr


def build_fixed_val_crops(
    val_paths: Sequence[Path],
    scale: int,
    luma_only: bool,
    max_images: int = 40,
    hr_crop: int = 384,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Pre-extract deterministic (lr_clean, lr_jpeg75, hr) validation crops for fast consistent eval."""
    crops = []
    # Make hr_crop divisible by 2*scale
    step = 2 * scale
    hr_crop = (hr_crop // step) * step
    rng = random.Random(20261210)
    for p in list(val_paths)[:max_images]:
        try:
            with Image.open(p) as raw_im:
                im = raw_im.convert("L" if luma_only else "RGB")
            w, h = im.size
            if w < hr_crop or h < hr_crop:
                continue
            # Center crop (high detail in anime illustrations & manga pages)
            x0 = (w - hr_crop) // 2
            y0 = (h - hr_crop) // 2
            hr = im.crop((x0, y0, x0 + hr_crop, y0 + hr_crop))
            lr_clean = degrade_hr_to_lr(hr, scale, rng, luma_only=luma_only, mode="clean")
            lr_jpg = degrade_hr_to_lr(hr, scale, rng, luma_only=luma_only, mode="jpeg75")

            def to_t(pil_im: Image.Image) -> torch.Tensor:
                arr = np.asarray(pil_im, dtype=np.float32) * (1.0 / 255.0)
                if luma_only:
                    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
                return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()

            crops.append((to_t(lr_clean), to_t(lr_jpg), to_t(hr)))
        except Exception:
            continue
    return crops


@torch.no_grad()
def evaluate_val_psnr(
    model: nn.Module,
    val_crops: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    psnr_clean_list = []
    psnr_jpg_list = []
    for lr_c, lr_j, hr in val_crops:
        hr_d = hr.to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out_c = model(lr_c.to(device)).float().clamp(0.0, 1.0)
            out_j = model(lr_j.to(device)).float().clamp(0.0, 1.0)
        # Shave 4px border for standard SR PSNR
        mse_c = float(((out_c[:, :, 4:-4, 4:-4] - hr_d[:, :, 4:-4, 4:-4]) ** 2).mean().item())
        mse_j = float(((out_j[:, :, 4:-4, 4:-4] - hr_d[:, :, 4:-4, 4:-4]) ** 2).mean().item())
        psnr_clean_list.append(10.0 * math.log10(1.0 / max(mse_c, 1e-10)))
        psnr_jpg_list.append(10.0 * math.log10(1.0 / max(mse_j, 1e-10)))
    return float(np.mean(psnr_clean_list)), float(np.mean(psnr_jpg_list))


def load_frozen_teacher(teacher_path: Path | None, device: torch.device) -> nn.Module | None:
    if teacher_path is None or not teacher_path.is_file():
        return None
    desc = ModelLoader(device=device).load_from_file(str(teacher_path))
    m = desc.model.eval().to(device=device, dtype=torch.bfloat16)
    for p in m.parameters():
        p.requires_grad_(False)
    print(f"[Teacher] Loaded frozen {teacher_path.name} ({desc.architecture.name}, scale={desc.scale}x) in BF16", flush=True)
    return m


def collect_dataset_paths(dataset_root: Path, luma_only: bool) -> tuple[list[Path], list[Path]]:
    art_train = sorted((dataset_root / "train_artcnn").glob("*.png"))
    manga_bw_train = sorted((dataset_root / "train_manga_bw").glob("*.png"))
    manga_col_train = sorted((dataset_root / "train_manga_color").glob("*.png"))
    art_val = sorted((dataset_root / "val_artcnn").glob("*.png"))
    manga_bw_val = sorted((dataset_root / "val_manga_bw").glob("*.png"))
    manga_col_val = sorted((dataset_root / "val_manga_color").glob("*.png"))

    if luma_only:
        # Monochrome manga specialist: 80% real B&W manga + 20% grayscale-converted anime/manga art for gradient/tone diversity
        train_paths = manga_bw_train * 3 + manga_col_train + art_train[: max(400, len(manga_bw_train) // 3)]
        val_paths = manga_bw_val[:40] + art_val[:10]
    else:
        # Full-color anime + manga universal student: balanced ~60% anime illustrations + ~40% manga (color + B&W text/halftones!)
        # Oversample manga_color and include manga_bw so RGB models also stay razor-sharp on manga text & halftones
        train_paths = art_train + manga_col_train * 3 + manga_bw_train[: max(800, len(art_train) // 2)]
        val_paths = art_val[:30] + manga_bw_val[:10] + manga_col_val[:5]

    print(
        f"[Dataset] luma_only={luma_only} | art_tr={len(art_train)} mbw_tr={len(manga_bw_train)} "
        f"mcol_tr={len(manga_col_train)} -> pool={len(train_paths)} | val={len(val_paths)}",
        flush=True,
    )
    assert len(train_paths) >= 50, f"Too few training images ({len(train_paths)}) in {dataset_root}"
    assert len(val_paths) >= 10, f"Too few validation images ({len(val_paths)}) in {dataset_root}"
    return train_paths, val_paths


def train_model(
    spec_name: str,
    dataset_root: Path,
    out_dir: Path,
    total_steps: int = 30_000,
    batch_size: int = 32,
    lr_patch: int = 64,
    lr: float = 5.0e-4,
    distill_weight: float = 0.15,
    teacher_path: Path | None = None,
    num_workers: int = 6,
    eval_every: int = 2000,
    seed: int = 42,
) -> Path:
    assert spec_name in WAVE4_SPECS, f"Unknown spec {spec_name}; choices={list(WAVE4_SPECS)}"
    spec = WAVE4_SPECS[spec_name]
    luma_only = spec.in_ch == 1
    diff_check = verify_collapse_exactness(spec)
    print(f"=== Training {spec.name} (ch={spec.in_ch}, {spec.scale}x, t={spec.tile_size}, collapse_check={diff_check:.1e}) ===", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA RTX 5070 required for Wave 4 training"

    train_paths, val_paths = collect_dataset_paths(dataset_root, luma_only=luma_only)
    val_crops = build_fixed_val_crops(val_paths, scale=spec.scale, luma_only=luma_only, max_images=40)

    # Bicubic baseline on exact val_crops for instant reference
    bic_c, bic_j = [], []
    for lc, lj, hr in val_crops:
        up_c = F.interpolate(lc, scale_factor=spec.scale, mode="bicubic", align_corners=False).clamp(0, 1)
        up_j = F.interpolate(lj, scale_factor=spec.scale, mode="bicubic", align_corners=False).clamp(0, 1)
        bic_c.append(10.0 * math.log10(1.0 / max(float(((up_c[:, :, 4:-4, 4:-4] - hr[:, :, 4:-4, 4:-4]) ** 2).mean()), 1e-10)))
        bic_j.append(10.0 * math.log10(1.0 / max(float(((up_j[:, :, 4:-4, 4:-4] - hr[:, :, 4:-4, 4:-4]) ** 2).mean()), 1e-10)))
    print(f"[Val Baseline] Bicubic clean={np.mean(bic_c):.2f} dB | jpeg75={np.mean(bic_j):.2f} dB (N={len(val_crops)})", flush=True)

    model = build_wave4_model(spec, deploy=False).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    t_path = teacher_path if teacher_path is not None else DEFAULT_TEACHERS.get(spec.scale)
    teacher = load_frozen_teacher(t_path, device) if distill_weight > 0.0 else None

    criterion = MultiModalSrLoss(in_ch=spec.in_ch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    warmup_steps = min(800, total_steps // 15)
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ds = AnimeMangaPatchDataset(
        train_paths,
        scale=spec.scale,
        lr_patch_size=lr_patch,
        luma_only=luma_only,
        virtual_length=total_steps * batch_size + batch_size * 4,
        seed=seed,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        drop_last=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / f"{spec.name}_best_ema.pt"
    best_score = -1.0
    ema_decay = 0.999

    t0 = time.perf_counter()
    running_loss = 0.0
    step = 0
    model.train()

    for lr_b, hr_b in loader:
        step += 1
        lr_b = lr_b.to(device, non_blocking=True)
        hr_b = hr_b.to(device, non_blocking=True)

        teacher_out = None
        if teacher is not None:
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                t_in = lr_b.repeat(1, 3, 1, 1) if luma_only else lr_b
                t_pred = teacher(t_in)
                teacher_out = t_pred.mean(dim=1, keepdim=True) if luma_only else t_pred

        optimizer.zero_grad(set_to_none=True)
        # Full FP32 (TF32 Tensor Cores on RTX 5070): prevents BF16 dead-ReLU collapse on small residuals!
        pred = model(lr_b)
        loss = criterion(pred, hr_b, teacher_out=teacher_out, distill_weight=distill_weight)
        act_reg = getattr(model, "last_act_reg", None)
        if act_reg is not None:
            loss = loss + 1e-3 * act_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        scheduler.step()

        # EMA update (ramped decay during early steps)
        d_eff = min(ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                p_ema.lerp_(p_cur, 1.0 - d_eff)

        running_loss += float(loss.item())

        if step % 500 == 0 or step == 100:
            dt = time.perf_counter() - t0
            avg_l = running_loss / (500 if step >= 500 else 100)
            running_loss = 0.0
            ips = step / max(dt, 1e-3)
            eta_m = (total_steps - step) / max(ips, 1e-3) / 60.0
            u1_act = getattr(model, "last_u1_active", 1.0)
            f_max = getattr(model, "last_f_max", 0.0)
            print(
                f"  [{spec.name}] step {step:6d}/{total_steps} | loss={avg_l:.5f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                f"fmax={f_max:.2f} u1={u1_act:.2f} | {ips:.1f} it/s | elapsed={dt/60:.1f}m ETA={eta_m:.1f}m",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            pc, pj = evaluate_val_psnr(ema_model, val_crops, device)
            score = 0.55 * pc + 0.45 * pj
            tag = ""
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "spec_name": spec.name,
                        "step": step,
                        "val_psnr_clean": pc,
                        "val_psnr_jpeg75": pj,
                        "ema_state": ema_model.state_dict(),
                    },
                    best_ckpt,
                )
                tag = " **BEST**"
            print(
                f"  >>> [VAL {spec.name} @{step}] clean={pc:.2f} dB (vs bic +{pc-np.mean(bic_c):.2f}) | "
                f"jpeg75={pj:.2f} dB (vs bic +{pj-np.mean(bic_j):.2f}) | score={score:.2f}{tag}",
                flush=True,
            )
            model.train()

        if step >= total_steps:
            break

    print(f"=== Finished {spec.name} in {(time.perf_counter()-t0)/60:.1f}m | best_score={best_score:.2f} -> {best_ckpt} ===", flush=True)
    return best_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, choices=sorted(WAVE4_SPECS.keys()))
    ap.add_argument("--dataset-root", type=Path, default=Path("E:/wave4_workspace/dataset"))
    ap.add_argument("--out-dir", type=Path, default=Path("E:/wave4_workspace/checkpoints"))
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-patch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--distill-weight", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_model(
        spec_name=args.spec,
        dataset_root=args.dataset_root,
        out_dir=args.out_dir,
        total_steps=args.steps,
        batch_size=args.batch_size,
        lr_patch=args.lr_patch,
        lr=args.lr,
        distill_weight=args.distill_weight,
        num_workers=args.workers,
        eval_every=args.eval_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
