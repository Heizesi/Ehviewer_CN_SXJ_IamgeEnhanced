"""RTX 5070 Wave 4.5 Perceptual Anime-6B Distillation + Real-ESRGAN 2nd-Order Blind SR Trainer.

Key upgrades over Wave 4 (L1-only S2D2):
1. Full-Resolution Hexagon-v79 `EhSRFullRes` (`C=64`, `B=8/10/12`, periodic residual skips every 4 blocks,
   `EcbRepConv` 7-branch reparameterization, folded tail-skip) — ZERO `S2D(2)` spatial halving blur!
2. Frozen `RealESRGAN_x4plus_anime_6B.pth` perceptual teacher across ALL 3 scales:
   - 4x: direct Anime 6B 4x sharp output
   - 3x / 2x: antialiased bicubic supersampling of Anime 6B's razor-sharp 4x output
   Because `t_a6b = Anime6B(lr)` is a deterministic crisp mapping of `lr`, high-weight distillation
   avoids the blurry one-to-many L1 conditional-mean trap while inheriting Anime 6B's artifact removal
   and crisp dark ink-line redrawing.
3. True Real-ESRGAN 2nd-order blind degradation (`degradation.py`, blur/sinc/double-JPEG/WebP).
4. 2-Stage Perceptual + GAN Training:
   - Stage 1 (65% steps): 0.70 Anime6B (Charbonnier + 0.35 Edge + 0.30 VGG19) + 0.30 HR (Charbonnier + 0.25 Edge + 0.20 VGG19)
   - Stage 2 (35% steps): + Real-ESRGAN `UNetDiscriminatorSN` adversarial polish (`lambda_gan = 0.03`)
5. Perceptual checkpoint selection (`vgg_dist_a6b`, `vgg_dist_hr`, `edge_ratio` on `real_blind` eval).
"""

from __future__ import annotations

import argparse
import copy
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
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archs import Wave4ArchSpec, build_wave4_model, verify_collapse_exactness
from degradation import degrade_hr_to_lr, random_augment_pair, sample_informative_hr_crop

Image.MAX_IMAGE_PIXELS = None


# Wave 4.5 Full-Resolution Hexagon v79 Pareto-optimal specs (ZERO S2D2 spatial halving)
WAVE4_SPECS: dict[str, Wave4ArchSpec] = {
    "ehsr_v4_rgb_x2": Wave4ArchSpec(
        name="ehsr_v4_rgb_x2",
        family="fullres",
        channels=64,
        num_blocks=8,
        scale=2,
        in_ch=3,
        tile_size=256,
        use_residual_skip=True,
    ),
    "ehsr_v4_rgb_x3": Wave4ArchSpec(
        name="ehsr_v4_rgb_x3",
        family="fullres",
        channels=64,
        num_blocks=10,
        scale=3,
        in_ch=3,
        tile_size=192,
        use_residual_skip=True,
    ),
    "ehsr_v4_rgb_x4": Wave4ArchSpec(
        name="ehsr_v4_rgb_x4",
        family="fullres",
        channels=64,
        num_blocks=12,
        scale=4,
        in_ch=3,
        tile_size=192,
        use_residual_skip=True,
    ),
    "ehsr_v4_luma_x2": Wave4ArchSpec(
        name="ehsr_v4_luma_x2",
        family="fullres",
        channels=64,
        num_blocks=8,
        scale=2,
        in_ch=1,
        tile_size=256,
        use_residual_skip=True,
    ),
    "ehsr_v4_luma_x3": Wave4ArchSpec(
        name="ehsr_v4_luma_x3",
        family="fullres",
        channels=64,
        num_blocks=10,
        scale=3,
        in_ch=1,
        tile_size=192,
        use_residual_skip=True,
    ),
    "ehsr_v4_luma_x4": Wave4ArchSpec(
        name="ehsr_v4_luma_x4",
        family="fullres",
        channels=64,
        num_blocks=12,
        scale=4,
        in_ch=1,
        tile_size=192,
        use_residual_skip=True,
    ),
}

TEACHER_WEIGHTS_DIR = Path("tools/export_sr_onnx/.cache_weights")
ANIME6B_TEACHER_PATH = TEACHER_WEIGHTS_DIR / "RealESRGAN_x4plus_anime_6B.pth"
DEFAULT_TEACHERS = {
    2: ANIME6B_TEACHER_PATH,
    3: ANIME6B_TEACHER_PATH,
    4: ANIME6B_TEACHER_PATH,
}


class AnimeMangaPatchDataset(Dataset):
    """High-throughput Anime & Manga SR patch dataset with worker-local decoded ring cache."""

    def __init__(
        self,
        image_paths: Sequence[Path],
        scale: int,
        lr_patch_size: int = 64,
        luma_only: bool = False,
        virtual_length: int = 200_000,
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
                lr = degrade_hr_to_lr(hr, self.scale, rng, luma_only=self.luma_only, mode="realesrgan")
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


class Vgg19PerceptualLoss(nn.Module):
    """Fast 4-layer VGG19 pre-activation perceptual loss (conv1_2, conv2_2, conv3_4, conv4_4) with single-pass dual target."""

    LAYER_INDICES = (2, 7, 16, 25)
    LAYER_WEIGHTS = (0.1, 0.2, 1.0, 1.0)

    def __init__(self) -> None:
        super().__init__()
        feats = tvm.vgg19(weights=tvm.VGG19_Weights.DEFAULT).features
        self.slices = nn.ModuleList()
        prev = 0
        for idx in self.LAYER_INDICES:
            self.slices.append(feats[prev : idx + 1])
            prev = idx + 1
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def extract(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = (x.clamp(0.0, 1.0) - self.mean.to(dtype=x.dtype)) / self.std.to(dtype=x.dtype)
        outs = []
        h = x
        for sl in self.slices:
            h = sl(h)
            outs.append(h)
        return outs

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=pred.device.type, dtype=torch.bfloat16):
            pf = self.extract(pred)
            with torch.no_grad():
                tf = self.extract(target)
        loss = torch.zeros((), device=pred.device, dtype=torch.float32)
        for p_f, t_f, w in zip(pf, tf, self.LAYER_WEIGHTS):
            loss = loss + w * F.l1_loss(p_f.float(), t_f.float())
        return loss

    def dual_forward(
        self,
        pred: torch.Tensor,
        t_target: torch.Tensor,
        hr_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute VGG19 perceptual losses against BOTH teacher and HR with a SINGLE pred forward+backward pass."""
        with torch.amp.autocast(device_type=pred.device.type, dtype=torch.bfloat16):
            pf = self.extract(pred)
            with torch.no_grad():
                tf = self.extract(t_target)
                hf = self.extract(hr_target)
        lt = torch.zeros((), device=pred.device, dtype=torch.float32)
        lh = torch.zeros((), device=pred.device, dtype=torch.float32)
        for p_f, t_f, h_f, w in zip(pf, tf, hf, self.LAYER_WEIGHTS):
            pf32 = p_f.float()
            lt = lt + w * F.l1_loss(pf32, t_f.float())
            lh = lh + w * F.l1_loss(pf32, h_f.float())
        return lt, lh


class UNetDiscriminatorSN(nn.Module):
    """Exact Real-ESRGAN UNet Discriminator with Spectral Normalization (per-pixel realism map)."""

    def __init__(self, num_in_ch: int = 3, num_feat: int = 64, skip_connection: bool = True) -> None:
        super().__init__()
        self.skip_connection = skip_connection
        self.conv0 = nn.Conv2d(num_in_ch, num_feat, kernel_size=3, stride=1, padding=1)
        self.conv1 = spectral_norm(nn.Conv2d(num_feat, num_feat * 2, 4, 2, 1, bias=False))
        self.conv2 = spectral_norm(nn.Conv2d(num_feat * 2, num_feat * 4, 4, 2, 1, bias=False))
        self.conv3 = spectral_norm(nn.Conv2d(num_feat * 4, num_feat * 8, 4, 2, 1, bias=False))
        self.conv4 = spectral_norm(nn.Conv2d(num_feat * 8, num_feat * 4, 3, 1, 1, bias=False))
        self.conv5 = spectral_norm(nn.Conv2d(num_feat * 4, num_feat * 2, 3, 1, 1, bias=False))
        self.conv6 = spectral_norm(nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1, bias=False))
        self.conv7 = spectral_norm(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv8 = spectral_norm(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(num_feat, 1, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = F.leaky_relu(self.conv0(x), 0.2, inplace=True)
        x1 = F.leaky_relu(self.conv1(x0), 0.2, inplace=True)
        x2 = F.leaky_relu(self.conv2(x1), 0.2, inplace=True)
        x3 = F.leaky_relu(self.conv3(x2), 0.2, inplace=True)

        x3 = F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        x4 = F.leaky_relu(self.conv4(x3), 0.2, inplace=True)
        if self.skip_connection:
            x4 = x4 + x2

        x4 = F.interpolate(x4, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        x5 = F.leaky_relu(self.conv5(x4), 0.2, inplace=True)
        if self.skip_connection:
            x5 = x5 + x1

        x5 = F.interpolate(x5, size=x0.shape[-2:], mode="bilinear", align_corners=False)
        x6 = F.leaky_relu(self.conv6(x5), 0.2, inplace=True)
        if self.skip_connection:
            x6 = x6 + x0

        out = F.leaky_relu(self.conv7(x6), 0.2, inplace=True)
        out = F.leaky_relu(self.conv8(out), 0.2, inplace=True)
        return self.conv9(out)


class PerceptualAnimeDistillLoss(nn.Module):
    """High-weight Anime-6B perceptual distillation + HR perceptual anchor + Sobel/Laplacian edge loss."""

    def __init__(self, in_ch: int = 3, vgg: Vgg19PerceptualLoss | None = None) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.vgg = vgg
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

    def edge_energy(self, x: torch.Tensor) -> float:
        c = self.in_ch
        gx = F.conv2d(x, self.kx, padding=1, groups=c)
        gy = F.conv2d(x, self.ky, padding=1, groups=c)
        return float((gx.abs() + gy.abs()).mean().item())

    def forward(
        self,
        pred: torch.Tensor,
        hr: torch.Tensor,
        teacher_out: torch.Tensor | None = None,
        teacher_weight: float = 0.70,
        vgg_weight_teacher: float = 0.28,
        vgg_weight_hr: float = 0.18,
    ) -> torch.Tensor:
        pred_f = pred.float()
        hr_f = hr.float()
        loss_hr = self.charbonnier(pred_f, hr_f) + 0.25 * self.edge_loss(pred_f, hr_f)

        if teacher_out is not None and teacher_weight > 0.0:
            t_f = teacher_out.float().clamp(0.0, 1.0)
            loss_t = self.charbonnier(pred_f, t_f) + 0.35 * self.edge_loss(pred_f, t_f)
            if self.vgg is not None and (vgg_weight_teacher > 0.0 or vgg_weight_hr > 0.0):
                v_t, v_h = self.vgg.dual_forward(pred_f, t_f, hr_f)
                loss_t = loss_t + vgg_weight_teacher * v_t
                loss_hr = loss_hr + vgg_weight_hr * v_h
            return teacher_weight * loss_t + (1.0 - teacher_weight) * loss_hr

        if self.vgg is not None and vgg_weight_hr > 0.0:
            loss_hr = loss_hr + vgg_weight_hr * self.vgg(pred_f, hr_f)
        return loss_hr


@torch.no_grad()
def run_anime6b_teacher(
    teacher: nn.Module,
    lr_b: torch.Tensor,
    target_scale: int,
    luma_only: bool,
) -> torch.Tensor:
    """Run frozen RealESRGAN_x4plus_anime_6B and supersample cleanly to target_scale in {2, 3, 4}."""
    with torch.amp.autocast(device_type=lr_b.device.type, dtype=torch.bfloat16):
        t_in = lr_b.repeat(1, 3, 1, 1) if luma_only else lr_b
        t4x = teacher(t_in).float().clamp(0.0, 1.0)
    if target_scale != 4:
        th = lr_b.shape[2] * target_scale
        tw = lr_b.shape[3] * target_scale
        t_out = F.interpolate(t4x, size=(th, tw), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    else:
        t_out = t4x
    if luma_only:
        t_out = (0.299 * t_out[:, 0:1] + 0.587 * t_out[:, 1:2] + 0.114 * t_out[:, 2:3]).clamp(0.0, 1.0)
    return t_out


def build_fixed_val_crops(
    val_paths: Sequence[Path],
    scale: int,
    luma_only: bool,
    max_images: int = 24,
    hr_crop: int = 384,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Pre-extract deterministic (lr_clean, lr_blind, hr) validation crops."""
    crops = []
    step = 2 * scale
    hr_crop = (hr_crop // step) * step
    rng = random.Random(20261211)
    for p in list(val_paths)[:max_images]:
        try:
            with Image.open(p) as raw_im:
                im = raw_im.convert("L" if luma_only else "RGB")
            w, h = im.size
            if w < hr_crop or h < hr_crop:
                continue
            x0 = (w - hr_crop) // 2
            y0 = (h - hr_crop) // 2
            hr = im.crop((x0, y0, x0 + hr_crop, y0 + hr_crop))
            lr_clean = degrade_hr_to_lr(hr, scale, rng, luma_only=luma_only, mode="clean")
            lr_blind = degrade_hr_to_lr(hr, scale, rng, luma_only=luma_only, mode="real_blind")

            def to_t(pil_im: Image.Image) -> torch.Tensor:
                arr = np.asarray(pil_im, dtype=np.float32) * (1.0 / 255.0)
                if luma_only:
                    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).contiguous()
                return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()

            crops.append((to_t(lr_clean), to_t(lr_blind), to_t(hr)))
        except Exception:
            continue
    return crops


@torch.no_grad()
def evaluate_val_perceptual(
    model: nn.Module,
    val_crops: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    teacher: nn.Module | None,
    criterion: PerceptualAnimeDistillLoss,
    vgg: Vgg19PerceptualLoss,
    scale: int,
    luma_only: bool,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    psnr_clean, psnr_blind, psnr_vs_a6b = [], [], []
    vgg_hr, vgg_a6b, edge_ratios = [], [], []
    for lr_c, lr_b, hr in val_crops:
        lc_d = lr_c.to(device)
        lb_d = lr_b.to(device)
        hr_d = hr.to(device)
        out_c = model(lc_d).float().clamp(0.0, 1.0)
        out_b = model(lb_d).float().clamp(0.0, 1.0)

        mse_c = float(((out_c[:, :, 4:-4, 4:-4] - hr_d[:, :, 4:-4, 4:-4]) ** 2).mean().item())
        mse_b = float(((out_b[:, :, 4:-4, 4:-4] - hr_d[:, :, 4:-4, 4:-4]) ** 2).mean().item())
        psnr_clean.append(10.0 * math.log10(1.0 / max(mse_c, 1e-10)))
        psnr_blind.append(10.0 * math.log10(1.0 / max(mse_b, 1e-10)))
        vgg_hr.append(float(vgg(out_b, hr_d).item()))

        e_out = criterion.edge_energy(out_b)
        e_hr = max(criterion.edge_energy(hr_d), 1e-6)
        edge_ratios.append(e_out / e_hr)

        if teacher is not None:
            t_b = run_anime6b_teacher(teacher, lb_d, scale, luma_only)
            mse_t = float(((out_b[:, :, 4:-4, 4:-4] - t_b[:, :, 4:-4, 4:-4]) ** 2).mean().item())
            psnr_vs_a6b.append(10.0 * math.log10(1.0 / max(mse_t, 1e-10)))
            vgg_a6b.append(float(vgg(out_b, t_b).item()))

    res = {
        "psnr_clean": float(np.mean(psnr_clean)),
        "psnr_blind": float(np.mean(psnr_blind)),
        "psnr_vs_a6b": float(np.mean(psnr_vs_a6b)) if psnr_vs_a6b else 0.0,
        "vgg_hr": float(np.mean(vgg_hr)),
        "vgg_a6b": float(np.mean(vgg_a6b)) if vgg_a6b else float(np.mean(vgg_hr)),
        "edge_ratio": float(np.mean(edge_ratios)),
    }
    # Lower composite perceptual score is better (balances Anime 6B fidelity + HR perceptual crispness + sharp EdgeRatio ~ 0.98)
    res["perceptual_score"] = 0.60 * res["vgg_a6b"] + 0.40 * res["vgg_hr"] + 0.10 * abs(res["edge_ratio"] - 0.98)
    return res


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
        train_paths = manga_bw_train * 3 + manga_col_train + art_train[: max(400, len(manga_bw_train) // 3)]
        val_paths = manga_bw_val[:20] + art_val[:8]
    else:
        train_paths = art_train + manga_col_train * 3 + manga_bw_train[: max(800, len(art_train) // 2)]
        val_paths = art_val[:16] + manga_bw_val[:6] + manga_col_val[:4]

    print(
        f"[Dataset] luma_only={luma_only} | art_tr={len(art_train)} mbw_tr={len(manga_bw_train)} "
        f"mcol_tr={len(manga_col_train)} -> pool={len(train_paths)} | val={len(val_paths)}",
        flush=True,
    )
    assert len(train_paths) >= 50
    assert len(val_paths) >= 10
    return train_paths, val_paths


def train_model(
    spec_name: str,
    dataset_root: Path,
    out_dir: Path,
    total_steps: int = 26_000,
    batch_size: int = 16,
    lr_patch: int = 64,
    lr: float = 3.5e-4,
    teacher_weight: float = 0.70,
    gan_start_frac: float = 0.65,
    gan_weight: float = 0.03,
    teacher_path: Path | None = None,
    num_workers: int = 6,
    eval_every: int = 2000,
    seed: int = 42,
) -> Path:
    assert spec_name in WAVE4_SPECS, f"Unknown spec {spec_name}; choices={list(WAVE4_SPECS)}"
    spec = WAVE4_SPECS[spec_name]
    luma_only = spec.in_ch == 1
    diff_check = verify_collapse_exactness(spec)
    print(
        f"=== Wave 4.5 Perceptual Training {spec.name} ({spec.family} C={spec.channels} B={spec.num_blocks} "
        f"ch={spec.in_ch} {spec.scale}x t={spec.tile_size} collapse={diff_check:.1e}) ===",
        flush=True,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for Wave 4.5 training"

    train_paths, val_paths = collect_dataset_paths(dataset_root, luma_only=luma_only)
    val_crops = build_fixed_val_crops(val_paths, scale=spec.scale, luma_only=luma_only, max_images=24)

    model = build_wave4_model(spec, deploy=False).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    t_path = teacher_path if teacher_path is not None else DEFAULT_TEACHERS.get(spec.scale)
    teacher = load_frozen_teacher(t_path, device)
    assert teacher is not None, f"Anime 6B teacher checkpoint not found at {t_path}"
    teacher = teacher.to(memory_format=torch.channels_last)

    vgg = Vgg19PerceptualLoss().to(device).to(memory_format=torch.channels_last)
    criterion = PerceptualAnimeDistillLoss(in_ch=spec.in_ch, vgg=vgg).to(device)

    disc = UNetDiscriminatorSN(num_in_ch=spec.in_ch, num_feat=48, skip_connection=True).to(device).to(memory_format=torch.channels_last)
    bce_loss = nn.BCEWithLogitsLoss()
    gan_start_step = int(round(total_steps * gan_start_frac))
    opt_g = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.0e-4, betas=(0.9, 0.99), weight_decay=0.0)

    warmup_steps = min(600, total_steps // 20)

    def lr_lambda_g(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        if step <= gan_start_step:
            prog = float(step - warmup_steps) / float(max(1, gan_start_step - warmup_steps))
            return 0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        prog2 = float(step - gan_start_step) / float(max(1, total_steps - gan_start_step))
        return 0.04 + 0.36 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog2)))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda_g)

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
    stage1_ckpt = out_dir / f"{spec.name}_stage1_ema.pt"
    best_ckpt = out_dir / f"{spec.name}_best_ema.pt"
    best_percep = 1e9
    best_stage2_percep = 1e9
    ema_decay = 0.999

    t0 = time.perf_counter()
    running_g = 0.0
    running_d = 0.0
    step = 0
    model.train()

    for lr_b, hr_b in loader:
        step += 1
        lr_b = lr_b.to(device, non_blocking=True)
        hr_b = hr_b.to(device, non_blocking=True)
        in_stage2 = step > gan_start_step and gan_weight > 0.0

        teacher_out = run_anime6b_teacher(teacher, lr_b, spec.scale, luma_only)

        # ---- Generator Step ----
        for p in disc.parameters():
            p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)

        pred = model(lr_b)
        t_w = teacher_weight if not in_stage2 else max(0.60, teacher_weight - 0.05)
        loss_g = criterion(
            pred,
            hr_b,
            teacher_out=teacher_out,
            teacher_weight=t_w,
            vgg_weight_teacher=0.28,
            vgg_weight_hr=0.18,
        )
        act_reg = getattr(model, "last_act_reg", None)
        if act_reg is not None:
            loss_g = loss_g + 5e-4 * act_reg

        if in_stage2:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                d_fake_for_g = disc(pred)
            loss_gan = bce_loss(d_fake_for_g.float(), torch.ones_like(d_fake_for_g, dtype=torch.float32))
            loss_g = loss_g + gan_weight * loss_gan

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_g.step()
        sched_g.step()

        # ---- Discriminator Step (Stage 2, batched real+fake every 2 steps for 2.5x faster GAN polish) ----
        if in_stage2 and (step & 1) == 0:
            for p in disc.parameters():
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            real_src = teacher_out if ((step >> 1) & 1) == 0 else hr_b
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                d_both = disc(torch.cat([real_src, pred.detach()], dim=0))
            d_real, d_fake = d_both.chunk(2, dim=0)
            loss_d = (
                0.50 * bce_loss(d_real.float(), torch.ones_like(d_real, dtype=torch.float32))
                + 0.50 * bce_loss(d_fake.float(), torch.zeros_like(d_fake, dtype=torch.float32))
            )
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()
            running_d += float(loss_d.item()) * 2.0

        # EMA update
        with torch.no_grad():
            d_eff = min(ema_decay, (1.0 + step) / (10.0 + step))
            for ep, mp in zip(ema_model.parameters(), model.parameters()):
                ep.mul_(d_eff).add_(mp, alpha=1.0 - d_eff)

        running_g += float(loss_g.item())

        if step % 500 == 0:
            dt = time.perf_counter() - t0
            sps = step / max(dt, 1e-3)
            eta_m = (total_steps - step) / max(sps, 1e-3) / 60.0
            cur_lr = opt_g.param_groups[0]["lr"]
            stage_tag = "S2-GAN" if in_stage2 else "S1-PER"
            d_str = f" lossD={running_d/500:.3f}" if in_stage2 else ""
            print(
                f"  [{spec.name} {stage_tag}] step {step:5d}/{total_steps} | lossG={running_g/500:.4f}{d_str} | "
                f"lr={cur_lr:.2e} | fmax={getattr(model, 'last_f_max', 0.0):.2f} | {sps:.1f} it/s | ETA {eta_m:.1f}m",
                flush=True,
            )
            running_g = 0.0
            running_d = 0.0

        if step == gan_start_step:
            metrics = evaluate_val_perceptual(ema_model, val_crops, teacher, criterion, vgg, spec.scale, luma_only, device)
            torch.save({"spec": spec.__dict__, "step": step, "ema_state": ema_model.state_dict(), **metrics}, stage1_ckpt)
            print(
                f"  >>> [STAGE 1 END] step {step} | vs_A6B={metrics['psnr_vs_a6b']:.2f}dB vggA6B={metrics['vgg_a6b']:.4f} "
                f"vggHR={metrics['vgg_hr']:.4f} edgeR={metrics['edge_ratio']:.3f} clean={metrics['psnr_clean']:.2f}dB",
                flush=True,
            )
            model.train()

        if step % eval_every == 0 or step == total_steps:
            metrics = evaluate_val_perceptual(ema_model, val_crops, teacher, criterion, vgg, spec.scale, luma_only, device)
            p_score = metrics["perceptual_score"]
            # Always prefer Stage-2 GAN-polished checkpoints once Stage 2 begins
            is_best = False
            if in_stage2:
                if p_score < best_stage2_percep:
                    best_stage2_percep = p_score
                    is_best = True
            elif p_score < best_percep:
                best_percep = p_score
                is_best = True

            if is_best:
                torch.save(
                    {
                        "spec": spec.__dict__,
                        "step": step,
                        "ema_state": ema_model.state_dict(),
                        "val_psnr_clean": metrics["psnr_clean"],
                        "val_psnr_blind": metrics["psnr_blind"],
                        "val_psnr_vs_a6b": metrics["psnr_vs_a6b"],
                        "val_vgg_a6b": metrics["vgg_a6b"],
                        "val_vgg_hr": metrics["vgg_hr"],
                        "val_edge_ratio": metrics["edge_ratio"],
                        "perceptual_score": p_score,
                    },
                    best_ckpt,
                )
            print(
                f"  >>> [VAL {spec.name}] step {step:5d} | vs_A6B={metrics['psnr_vs_a6b']:.2f}dB "
                f"vggA6B={metrics['vgg_a6b']:.4f} vggHR={metrics['vgg_hr']:.4f} edgeR={metrics['edge_ratio']:.3f} "
                f"clean={metrics['psnr_clean']:.2f}dB blind={metrics['psnr_blind']:.2f}dB "
                f"score={p_score:.4f} {'*BEST*' if is_best else ''}",
                flush=True,
            )
            model.train()

        if step >= total_steps:
            break

    return best_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, choices=sorted(WAVE4_SPECS.keys()))
    ap.add_argument("--dataset-root", type=Path, default=Path("E:/wave4_workspace/dataset"))
    ap.add_argument("--out-dir", type=Path, default=Path("E:/wave4_workspace/checkpoints_v45"))
    ap.add_argument("--steps", type=int, default=26_000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-patch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--teacher-weight", type=float, default=0.70)
    ap.add_argument("--gan-start-frac", type=float, default=0.65)
    ap.add_argument("--gan-weight", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=2000)
    args = ap.parse_args()

    train_model(
        spec_name=args.spec,
        dataset_root=args.dataset_root,
        out_dir=args.out_dir,
        total_steps=args.steps,
        batch_size=args.batch_size,
        lr_patch=args.lr_patch,
        lr=args.lr,
        teacher_weight=args.teacher_weight,
        gan_start_frac=args.gan_start_frac,
        gan_weight=args.gan_weight,
        num_workers=args.workers,
        eval_every=args.eval_every,
    )


if __name__ == "__main__":
    main()
