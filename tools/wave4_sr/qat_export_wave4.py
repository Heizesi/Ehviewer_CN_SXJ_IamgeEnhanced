"""Deploy-before-QAT W8A8 Perceptual Quantization & Zero-Barrier ONNX Export for Wave 4.5 (FullRes & S2D2).

Key upgrade over Wave 4 QAT:
1. Supports BOTH `EhSRFullResDeploy` (Wave 4.5 default, zero S2D2 halving) and `EhSRS2D2Deploy`.
2. Bit-exact FP32 SmoothQuant equalization:
   - Aligns the residual skip chain (`stem`, `blocks[3,7,11]`) to peak ~1.0 matching `x in [0, 1]` inside
     `Concat([f, x])` (preserving full 8-bit precision on the raw image skip with 0 flat drift!).
   - Equalizes every non-residual consecutive `Conv -> ReLU -> Conv` pair.
3. Perceptual W8A8 LSQ/STE QAT (`1,500` steps) supervised **100% against the frozen sharp FP32 EMA model**
   using `L1 + 1.5*MSE + 0.35*Edge + 0.12*VGG19` so NONE of the GAN/Anime-6B sharpness is blurred away by
   ground-truth L1 averaging during quantization!
"""

from __future__ import annotations

import argparse
import copy
import io
import math
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Sequence

import numpy as np
import onnx
from onnx import version_converter
import onnxruntime as ort
from onnxruntime.quantization import CalibrationMethod, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "export_sr_onnx"))
from archs import EhSRFullResDeploy, EhSRS2D2Deploy, Wave4ArchSpec, build_wave4_model
from degradation import degrade_hr_to_lr, sample_informative_hr_crop
from silicon_probe_export import wrap_io_nhwc_qdq_uint8_any_ch
from train_wave4 import PerceptualAnimeDistillLoss, Vgg19PerceptualLoss, WAVE4_SPECS, collect_dataset_paths

try:
    import onnxsim
except ImportError:
    onnxsim = None


class _SimpleDataReader:
    def __init__(self, input_name: str, samples: Sequence[np.ndarray]) -> None:
        self._name = input_name
        self._samples = list(samples)
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self._samples):
            return None
        v = self._samples[self._idx]
        self._idx += 1
        return {self._name: v}

    def rewind(self) -> None:
        self._idx = 0


class LsqActU8Pos(nn.Module):
    """Per-tensor QUInt8 fake-quantizer; locks lo=0, zp=0 when `non_negative=True` (post-ReLU)."""

    def __init__(self, lo: float, hi: float, non_negative: bool = True) -> None:
        super().__init__()
        self.non_negative = bool(non_negative)
        init_lo = 0.0 if self.non_negative else min(float(lo), 0.0)
        init_hi = max(float(hi), 1e-3)
        self.lo = nn.Parameter(torch.tensor(init_lo, dtype=torch.float32), requires_grad=not self.non_negative)
        self.hi = nn.Parameter(torch.tensor(init_hi, dtype=torch.float32))
        self.register_buffer("min_hi", torch.tensor(max(init_hi * 0.45, 1e-3), dtype=torch.float32))

    def get_scale_zp(self) -> tuple[float, int]:
        lo = torch.tensor(0.0, device=self.hi.device) if self.non_negative else torch.clamp(self.lo, max=0.0)
        hi = torch.maximum(self.hi, self.min_hi)
        scale = (hi - lo) / 255.0
        zp = 0 if self.non_negative else int(torch.clamp(torch.round(-lo / scale), 0.0, 255.0).item())
        return float(scale.detach().item()), zp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lo = torch.zeros_like(self.hi) if self.non_negative else torch.clamp(self.lo, max=0.0)
        hi = torch.maximum(self.hi, self.min_hi)
        scale = (hi - lo) / 255.0
        zp = torch.zeros_like(self.hi) if self.non_negative else torch.clamp(torch.round(-lo / scale), 0.0, 255.0).detach()
        u = x / scale + zp
        u_c = torch.clamp(u, 0.0, 255.0)
        q = u_c + (torch.round(u_c) - u_c).detach()
        return (q - zp) * scale


def fake_quant_weight_s8(w: torch.Tensor) -> torch.Tensor:
    amax = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    scale = amax / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return w + (q * scale - w).detach()


def fq_conv2d(conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    return F.conv2d(x, fake_quant_weight_s8(conv.weight), conv.bias, stride=conv.stride, padding=conv.padding)


@torch.no_grad()
def equalize_fullres_smoothquant(deploy_m: EhSRFullResDeploy, calib_x: torch.Tensor, alpha: float = 0.70) -> EhSRFullResDeploy:
    """Bit-exact FP32 SmoothQuant + residual-chain Concat([f, x]) alignment for EhSRFullResDeploy."""
    m = copy.deepcopy(deploy_m).eval().cpu().float()
    x = calib_x.cpu().float()

    # Step 1: Collect peaks along residual-skip chain and align final f peak -> ~1.0 matching x in [0, 1]
    f0 = F.relu(m.stem(x))
    f = f0
    res_peaks = [f0.amax(dim=(0, 2, 3)).clamp(min=1e-4)]
    for idx, blk in enumerate(m.blocks):
        f = F.relu(blk(f))
        if m.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(m.blocks):
            f = f + f0
            res_peaks.append(f.amax(dim=(0, 2, 3)).clamp(min=1e-4))
    if m.use_residual_skip:
        f = f + f0
        res_peaks.append(f.amax(dim=(0, 2, 3)).clamp(min=1e-4))
    else:
        res_peaks = [f.amax(dim=(0, 2, 3)).clamp(min=1e-4)]

    if m.use_residual_skip:
        # Scale entire residual-connected skeleton (stem, blocks[3, 7, 11...]) by one exact vector s_res
        s_res = torch.stack(res_peaks, dim=0).amax(dim=0).clamp(min=0.25, max=16.0)
        m.stem.weight.div_(s_res[:, None, None, None])
        if m.stem.bias is not None:
            m.stem.bias.div_(s_res)
        for idx, blk in enumerate(m.blocks):
            if idx == 0 or (idx % 4 == 0):
                blk.weight.mul_(s_res[None, :, None, None])
            if (idx + 1) % 4 == 0 or idx == len(m.blocks) - 1:
                blk.weight.div_(s_res[:, None, None, None])
                if blk.bias is not None:
                    blk.bias.div_(s_res)
        m.tail_conv.weight[:, : m.channels].mul_(s_res[None, :, None, None])
    else:
        s_last = res_peaks[0].clamp(min=0.25, max=16.0)
        m.blocks[-1].weight.div_(s_last[:, None, None, None])
        if m.blocks[-1].bias is not None:
            m.blocks[-1].bias.div_(s_last)
        m.tail_conv.weight[:, : m.channels].mul_(s_last[None, :, None, None])

    # Step 2: Re-measure non-residual consecutive block peaks and apply bit-exact SmoothQuant
    f0 = F.relu(m.stem(x))
    f = f0
    block_peaks: list[torch.Tensor] = []
    for idx, blk in enumerate(m.blocks):
        f = F.relu(blk(f))
        block_peaks.append(f.amax(dim=(0, 2, 3)).clamp(min=1e-4))
        if m.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(m.blocks):
            f = f + f0

    for i in range(len(m.blocks) - 1):
        if m.use_residual_skip and ((i + 1) % 4 == 0):
            continue
        c_cur = m.blocks[i]
        c_nxt = m.blocks[i + 1]
        a_pk = block_peaks[i]
        w_pk = c_nxt.weight.detach().abs().amax(dim=(0, 2, 3)).clamp(min=1e-4)
        s = a_pk.pow(alpha) / w_pk.pow(1.0 - alpha)
        s = (s / s.log().mean().exp()).clamp(min=0.15, max=8.0)
        c_cur.weight.div_(s[:, None, None, None])
        if c_cur.bias is not None:
            c_cur.bias.div_(s)
        c_nxt.weight.mul_(s[None, :, None, None])

    return m


@torch.no_grad()
def equalize_s2d2_smoothquant(deploy_m: EhSRS2D2Deploy, calib_x: torch.Tensor, alpha: float = 0.75) -> EhSRS2D2Deploy:
    """Bit-exact FP32 SmoothQuant on Conv->ReLU->Conv + Concat([u1, x]) scale matching."""
    m = copy.deepcopy(deploy_m).eval().cpu().float()
    x = calib_x.cpu().float()
    sx = m.s2d(x)
    f0 = F.relu(m.stem(sx))
    f = f0
    block_peaks: list[torch.Tensor] = []
    for idx, blk in enumerate(m.blocks):
        f = F.relu(blk(f))
        block_peaks.append(f.amax(dim=(0, 2, 3)).clamp(min=1e-4))
        if m.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(m.blocks):
            f = f + f0
    if m.use_residual_skip:
        f = f + f0

    for i in range(len(m.blocks) - 1):
        if m.use_residual_skip and ((i + 1) % 4 == 0):
            continue
        c_cur = m.blocks[i]
        c_nxt = m.blocks[i + 1]
        a_pk = block_peaks[i]
        w_pk = c_nxt.weight.detach().abs().amax(dim=(0, 2, 3)).clamp(min=1e-4)
        s = a_pk.pow(alpha) / w_pk.pow(1.0 - alpha)
        s = (s / s.log().mean().exp()).clamp(min=0.1, max=10.0)
        c_cur.weight.div_(s[:, None, None, None])
        if c_cur.bias is not None:
            c_cur.bias.div_(s)
        c_nxt.weight.mul_(s[None, :, None, None])

    if m.two_stage:
        u1 = F.relu(F.pixel_shuffle(m.up1_conv(f), 2))
        u1_pk = u1.amax(dim=(0, 2, 3)).clamp(min=1e-4)
        s_u1 = u1_pk.clamp(min=0.1, max=20.0)
        s_up1 = s_u1.repeat_interleave(4)
        m.up1_conv.weight.div_(s_up1[:, None, None, None])
        if m.up1_conv.bias is not None:
            m.up1_conv.bias.div_(s_up1)
        if len(m.refine_blocks) > 0:
            m.refine_blocks[0].weight[:, : m.mid_c].mul_(s_u1[None, :, None, None])
            u1_eq = F.relu(F.pixel_shuffle(m.up1_conv(f), 2))
            for ri, rblk in enumerate(m.refine_blocks):
                u1_eq = F.relu(rblk(torch.cat([u1_eq, x], dim=1) if ri == 0 else u1_eq))
            r_pk = u1_eq.amax(dim=(0, 2, 3)).clamp(min=0.1, max=20.0)
            m.refine_blocks[-1].weight.div_(r_pk[:, None, None, None])
            if m.refine_blocks[-1].bias is not None:
                m.refine_blocks[-1].bias.div_(r_pk)
            m.tail_conv.weight[:, : m.mid_c].mul_(r_pk[None, :, None, None])
        else:
            m.tail_conv.weight[:, : m.mid_c].mul_(s_u1[None, :, None, None])
    return m


class QatFullResWrapper(nn.Module):
    """Exact W8A8 QAT wrapper mirroring QNN HTP's runtime U8 activation & S8 weight quantization for EhSRFullResDeploy."""

    def __init__(self, deploy_m: EhSRFullResDeploy, calib_x: torch.Tensor) -> None:
        super().__init__()
        self.m = copy.deepcopy(deploy_m).float()
        self.q_blocks = nn.ModuleList()
        self.q_adds = nn.ModuleList()
        self.q_up1 = None
        self.q_refines = nn.ModuleList()

        with torch.no_grad():
            x = torch.round(calib_x.clamp(0.0, 1.0) * 255.0) / 255.0
            f0 = F.relu(self.m.stem(x))
            self.q_stem = LsqActU8Pos(0.0, float(torch.quantile(f0.flatten(), 0.9999).item()), non_negative=True)
            f = f0
            for idx, blk in enumerate(self.m.blocks):
                f = F.relu(blk(f))
                self.q_blocks.append(LsqActU8Pos(0.0, float(torch.quantile(f.flatten(), 0.9999).item()), non_negative=True))
                if self.m.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(self.m.blocks):
                    f = f + f0
                    self.q_adds.append(LsqActU8Pos(0.0, float(torch.quantile(f.flatten(), 0.9999).item()), non_negative=True))
            if self.m.use_residual_skip:
                f = f + f0
                self.q_adds.append(LsqActU8Pos(0.0, float(torch.quantile(f.flatten(), 0.9999).item()), non_negative=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = torch.clamp(torch.round(x * 255.0), 0.0, 255.0) / 255.0
        f0 = self.q_stem(F.relu(fq_conv2d(self.m.stem, x_q)))
        f = f0
        add_idx = 0
        for idx, blk in enumerate(self.m.blocks):
            f = self.q_blocks[idx](F.relu(fq_conv2d(blk, f)))
            if self.m.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(self.m.blocks):
                f = self.q_adds[add_idx](f + f0)
                add_idx += 1
        if self.m.use_residual_skip:
            f = self.q_adds[add_idx](f + f0)
        out = F.pixel_shuffle(fq_conv2d(self.m.tail_conv, torch.cat([f, x_q], dim=1)), self.m.scale)
        u = torch.clamp(out * 255.0, 0.0, 255.0)
        return (u + (torch.round(u) - u).detach()) / 255.0


class QatS2D2Wrapper(nn.Module):
    """Exact W8A8 QAT wrapper for legacy EhSRS2D2Deploy."""

    def __init__(self, deploy_m: EhSRS2D2Deploy, calib_x: torch.Tensor) -> None:
        super().__init__()
        self.m = copy.deepcopy(deploy_m).float()
        self.q_blocks = nn.ModuleList()
        self.q_adds = nn.ModuleList()
        self.q_refines = nn.ModuleList()

        with torch.no_grad():
            x = torch.round(calib_x.clamp(0.0, 1.0) * 255.0) / 255.0
            sx = self.m.s2d(x)
            f0 = F.relu(self.m.stem(sx))
            self.q_stem = LsqActU8Pos(0.0, float(torch.quantile(f0.flatten(), 0.9999).item()), non_negative=True)
            f = f0
            for idx, blk in enumerate(self.m.blocks):
                f = F.relu(blk(f))
                self.q_blocks.append(LsqActU8Pos(0.0, float(torch.quantile(f.flatten(), 0.9999).item()), non_negative=True))
                if self.m.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(self.m.blocks):
                    f = f + f0
                    self.q_adds.append(LsqActU8Pos(0.0, float(torch.quantile(f.flatten(), 0.9999).item()), non_negative=True))
            if self.m.use_residual_skip:
                f = f + f0
                self.q_adds.append(LsqActU8Pos(0.0, float(torch.quantile(f.flatten(), 0.9999).item()), non_negative=True))
            if self.m.two_stage:
                u1 = F.relu(F.pixel_shuffle(self.m.up1_conv(f), 2))
                self.q_up1 = LsqActU8Pos(0.0, float(torch.quantile(u1.flatten(), 0.9999).item()), non_negative=True)
                for ri, rblk in enumerate(self.m.refine_blocks):
                    u1 = F.relu(rblk(torch.cat([u1, x], dim=1) if ri == 0 else u1))
                    self.q_refines.append(LsqActU8Pos(0.0, float(torch.quantile(u1.flatten(), 0.9999).item()), non_negative=True))
            else:
                self.q_up1 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = torch.clamp(torch.round(x * 255.0), 0.0, 255.0) / 255.0
        sx = self.m.s2d(x_q)
        f0 = self.q_stem(F.relu(fq_conv2d(self.m.stem, sx)))
        f = f0
        add_idx = 0
        for idx, blk in enumerate(self.m.blocks):
            f = self.q_blocks[idx](F.relu(fq_conv2d(blk, f)))
            if self.m.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(self.m.blocks):
                f = self.q_adds[add_idx](f + f0)
                add_idx += 1
        if self.m.use_residual_skip:
            f = self.q_adds[add_idx](f + f0)
        if not self.m.two_stage:
            out = F.pixel_shuffle(fq_conv2d(self.m.tail_conv, torch.cat([f, sx], dim=1)), 2 * self.m.scale)
        else:
            u1 = self.q_up1(F.relu(F.pixel_shuffle(fq_conv2d(self.m.up1_conv, f), 2)))
            for ri, rblk in enumerate(self.m.refine_blocks):
                u1 = self.q_refines[ri](F.relu(fq_conv2d(rblk, torch.cat([u1, x_q], dim=1) if ri == 0 else u1)))
            out = F.pixel_shuffle(fq_conv2d(self.m.tail_conv, torch.cat([u1, x_q], dim=1)), self.m.scale)
        u = torch.clamp(out * 255.0, 0.0, 255.0)
        return (u + (torch.round(u) - u).detach()) / 255.0


def build_real_qat_patches(
    paths: Sequence[Path],
    scale: int,
    luma_only: bool,
    lr_patch: int = 80,
    count: int = 512,
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    lrs, hrs = [], []
    hr_sz = lr_patch * scale
    for _ in range(count * 2):
        if len(lrs) >= count:
            break
        p = paths[rng.randrange(len(paths))]
        try:
            with Image.open(p) as raw:
                im = raw.convert("L" if luma_only else "RGB")
            hr = sample_informative_hr_crop(im, hr_sz, rng, max_tries=4)
            lr = degrade_hr_to_lr(hr, scale, rng, luma_only=luma_only, mode="realesrgan")
            hr_np = np.asarray(hr, dtype=np.float32) * (1.0 / 255.0)
            lr_np = np.asarray(lr, dtype=np.float32) * (1.0 / 255.0)
            if luma_only:
                lrs.append(torch.from_numpy(lr_np).unsqueeze(0))
                hrs.append(torch.from_numpy(hr_np).unsqueeze(0))
            else:
                lrs.append(torch.from_numpy(lr_np).permute(2, 0, 1))
                hrs.append(torch.from_numpy(hr_np).permute(2, 0, 1))
        except Exception:
            continue
    return torch.stack(lrs, dim=0), torch.stack(hrs, dim=0)


def run_gpu_w8a8_qat_and_export(
    spec_name: str,
    ckpt_path: Path,
    dataset_root: Path,
    out_onnx: Path,
    qat_steps: int = 1500,
    batch_size: int = 16,
    lr: float = 8.0e-5,
) -> dict:
    spec = WAVE4_SPECS[spec_name]
    luma_only = spec.in_ch == 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    train_m = build_wave4_model(spec, deploy=False).eval()
    train_m.load_state_dict(ckpt["ema_state"])
    deploy_fp32 = train_m.collapse_to_deploy().eval()
    tx = torch.rand(1, spec.in_ch, 64, 64)
    with torch.no_grad():
        collapse_diff = float((train_m(tx) - deploy_fp32(tx)).abs().max().item())
    print(
        f"[QAT {spec.name}] Loaded step={ckpt.get('step')} vs_A6B={ckpt.get('val_psnr_vs_a6b', 0):.2f}dB "
        f"edgeR={ckpt.get('val_edge_ratio', 0):.3f} collapse_diff={collapse_diff:.2e}",
        flush=True,
    )
    assert collapse_diff < 5e-4, f"Collapse drift too large: {collapse_diff}"

    train_paths, val_paths = collect_dataset_paths(dataset_root, luma_only=luma_only)
    qat_lr_sz = 64 if spec.scale >= 3 else 80
    qat_lr, _ = build_real_qat_patches(train_paths, spec.scale, luma_only, lr_patch=qat_lr_sz, count=512, seed=2026)
    val_lr, _ = build_real_qat_patches(val_paths, spec.scale, luma_only, lr_patch=qat_lr_sz, count=48, seed=9999)

    if isinstance(deploy_fp32, EhSRFullResDeploy):
        eq_fp32 = equalize_fullres_smoothquant(deploy_fp32, qat_lr[:24])
    else:
        eq_fp32 = equalize_s2d2_smoothquant(deploy_fp32, qat_lr[:24])
    with torch.no_grad():
        eq_diff = float((deploy_fp32(tx) - eq_fp32(tx)).abs().max().item())
    print(f"[QAT {spec.name}] SmoothQuant bit-exact diff={eq_diff:.2e}", flush=True)
    assert eq_diff < 1e-3, f"SmoothQuant drift too large: {eq_diff}"

    teacher_fp32 = copy.deepcopy(eq_fp32).eval().to(device)
    for p in teacher_fp32.parameters():
        p.requires_grad_(False)

    vgg = Vgg19PerceptualLoss().to(device)
    edge_crit = PerceptualAnimeDistillLoss(in_ch=spec.in_ch, vgg=None).to(device)

    if isinstance(eq_fp32, EhSRFullResDeploy):
        qat_m: nn.Module = QatFullResWrapper(eq_fp32, qat_lr[:32]).to(device)
    else:
        qat_m = QatS2D2Wrapper(eq_fp32, qat_lr[:32]).to(device)

    @torch.no_grad()
    def eval_qat_fidelity() -> tuple[float, float]:
        qat_m.eval()
        psnr_fp32, edge_ratios = [], []
        for i in range(0, len(val_lr), 16):
            xb = val_lr[i : i + 16].to(device)
            yt = teacher_fp32(xb).clamp(0.0, 1.0)
            yq = qat_m(xb).clamp(0.0, 1.0)
            edge_ratios.append(edge_crit.edge_energy(yq) / max(edge_crit.edge_energy(yt), 1e-6))
            for b in range(xb.shape[0]):
                m1 = float(((yq[b] - yt[b]) ** 2).mean().item())
                psnr_fp32.append(10.0 * math.log10(1.0 / max(m1, 1e-10)))
        return float(np.mean(psnr_fp32)), float(np.mean(edge_ratios))

    p0_fp32, e0 = eval_qat_fidelity()
    print(f"[QAT {spec.name}] Pre-QAT (init): vs_FP32={p0_fp32:.2f} dB | edgeKeep={e0:.3f}", flush=True)

    weight_params = [p for n, p in qat_m.named_parameters() if not (n.endswith(".lo") or n.endswith(".hi"))]
    act_params = [p for n, p in qat_m.named_parameters() if (n.endswith(".lo") or n.endswith(".hi"))]
    opt = torch.optim.AdamW(
        [
            {"params": weight_params, "lr": lr, "weight_decay": 0.0},
            {"params": act_params, "lr": lr * 4.0, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=qat_steps, eta_min=lr * 0.05)

    best_state = copy.deepcopy(qat_m.state_dict())
    best_fid = p0_fp32
    t0 = time.perf_counter()
    n_pool = len(qat_lr)

    for st in range(1, qat_steps + 1):
        qat_m.train()
        idx = torch.randint(0, n_pool, (batch_size,))
        xb = qat_lr[idx].to(device)
        with torch.no_grad():
            yt = teacher_fp32(xb).clamp(0.0, 1.0)

        yq = qat_m(xb)
        # 100% faithful perceptual matching to the sharp FP32 EMA model (preserves all Anime-6B/GAN crispness!)
        loss = (
            F.l1_loss(yq, yt)
            + 1.5 * F.mse_loss(yq, yt)
            + 0.35 * edge_crit.edge_loss(yq, yt)
            + 0.12 * vgg(yq, yt)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(qat_m.parameters(), 1.0)
        opt.step()
        sched.step()

        if st % 500 == 0 or st == qat_steps:
            pf, er = eval_qat_fidelity()
            if pf > best_fid:
                best_fid = pf
                best_state = copy.deepcopy(qat_m.state_dict())
            print(
                f"  [QAT {spec.name}] step {st:4d}/{qat_steps} ({time.perf_counter()-t0:.1f}s) | "
                f"vs_FP32={pf:.2f} dB (best {best_fid:.2f}) | edgeKeep={er:.3f}",
                flush=True,
            )

    qat_m.load_state_dict(best_state)
    qat_deploy = qat_m.m.eval().cpu().float()

    dummy = torch.zeros(1, spec.in_ch, spec.tile_size, spec.tile_size, dtype=torch.float32)
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            qat_deploy,
            (dummy,),
            buf,
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    raw = onnx.load_from_string(buf.getvalue())
    if onnxsim is not None:
        raw, ok = onnxsim.simplify(raw)
        assert ok
    raw = version_converter.convert_version(raw, 21)
    if raw.ir_version > 9:
        raw.ir_version = 9

    calib_tiles_t, _ = build_real_qat_patches(val_paths, spec.scale, luma_only, lr_patch=spec.tile_size, count=24, seed=777)
    calib_np = [calib_tiles_t[i : i + 1].numpy().astype(np.float32) for i in range(len(calib_tiles_t))]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        fp32_p = td_p / "fp32.onnx"
        prep_p = td_p / "prep.onnx"
        qdq_p = td_p / "qdq.onnx"
        onnx.save_model(raw, str(fp32_p), save_as_external_data=False)
        quant_pre_process(str(fp32_p), str(prep_p), skip_symbolic_shape=False, skip_optimization=False)

        prep_m = onnx.load(str(prep_p))
        relu_outs = [n.output[0] for n in prep_m.graph.node if n.op_type == "Relu"]
        add_outs = [n.output[0] for n in prep_m.graph.node if n.op_type == "Add"]

        learned_relus: list[LsqActU8Pos] = [qat_m.q_stem] + list(qat_m.q_blocks)
        if qat_m.q_up1 is not None:
            learned_relus.append(qat_m.q_up1)
        learned_relus.extend(list(qat_m.q_refines))
        learned_adds: list[LsqActU8Pos] = list(qat_m.q_adds)
        init_overrides: dict[str, list[dict]] = {
            "input": [{"quant_type": QuantType.QUInt8, "scale": np.array(1.0 / 255.0, dtype=np.float32), "zero_point": np.array(0, dtype=np.uint8)}],
            "output": [{"quant_type": QuantType.QUInt8, "scale": np.array(1.0 / 255.0, dtype=np.float32), "zero_point": np.array(0, dtype=np.uint8)}],
        }
        if len(relu_outs) == len(learned_relus):
            for tname, mod in zip(relu_outs, learned_relus):
                sc, zp = mod.get_scale_zp()
                init_overrides[tname] = [{"quant_type": QuantType.QUInt8, "scale": np.array(sc, dtype=np.float32), "zero_point": np.array(zp, dtype=np.uint8)}]
        if len(add_outs) == len(learned_adds):
            for tname, mod in zip(add_outs, learned_adds):
                sc, zp = mod.get_scale_zp()
                init_overrides[tname] = [{"quant_type": QuantType.QUInt8, "scale": np.array(sc, dtype=np.float32), "zero_point": np.array(zp, dtype=np.uint8)}]
        print(
            f"[QAT {spec.name}] Applied TensorQuantOverrides: relus={len(relu_outs)}/{len(learned_relus)} "
            f"adds={len(add_outs)}/{len(learned_adds)} (total={len(init_overrides)})",
            flush=True,
        )

        qcfg = get_qnn_qdq_config(
            model_input=str(prep_p),
            calibration_data_reader=_SimpleDataReader("input", calib_np),
            calibrate_method=CalibrationMethod.Percentile,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            init_overrides=init_overrides,
        )
        quantize(str(prep_p), str(qdq_p), qcfg)
        qdq_m = onnx.load(str(qdq_p))

    if qdq_m.ir_version > 9:
        qdq_m.ir_version = 9
    wrapped = wrap_io_nhwc_qdq_uint8_any_ch(qdq_m, tile_size=spec.tile_size, scale=spec.scale, channels=spec.in_ch)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(wrapped, str(out_onnx), save_as_external_data=False)

    # Verify exported ONNX on ORT CPU vs original FP32 deploy model + flat color drift
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    psnrs = []
    for i in range(min(10, len(calib_np))):
        x_nchw = calib_np[i]
        with torch.no_grad():
            y_ref = (deploy_fp32(torch.from_numpy(x_nchw)).clamp(0.0, 1.0).numpy()[0] * 255.0).transpose(1, 2, 0)
        x_u8 = np.clip(np.round(x_nchw[0].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)[None]
        y_q = sess.run([out_name], {in_name: x_u8})[0][0].astype(np.float32)
        mse = float(np.mean((y_q - y_ref) ** 2))
        psnrs.append(10.0 * math.log10((255.0 * 255.0) / max(mse, 1e-8)))

    flat_maes = []
    for fv in (255, 128, 0):
        x_f = np.full((1, spec.tile_size, spec.tile_size, spec.in_ch), fv, dtype=np.uint8)
        y_f = sess.run([out_name], {in_name: x_f})[0][0].astype(np.float32)
        flat_maes.append(float(np.mean(np.abs(y_f - float(fv)))))

    sz = out_onnx.stat().st_size
    print(
        f"[EXPORT OK] {out_onnx.name} ({sz/1024:.1f} KB) | ORT W8A8 vs FP32: mean={np.mean(psnrs):.2f} dB "
        f"min={np.min(psnrs):.2f} dB | flatMAE W/G/B={flat_maes[0]:.2f}/{flat_maes[1]:.2f}/{flat_maes[2]:.2f}",
        flush=True,
    )
    return {
        "onnx_path": str(out_onnx),
        "size_bytes": sz,
        "ort_vs_fp32_mean_db": float(np.mean(psnrs)),
        "ort_vs_fp32_min_db": float(np.min(psnrs)),
        "flat_mae_wgb": flat_maes,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, choices=sorted(WAVE4_SPECS.keys()))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, default=Path("E:/wave4_workspace/dataset"))
    ap.add_argument("--out-onnx", type=Path, required=True)
    ap.add_argument("--qat-steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=8.0e-5)
    args = ap.parse_args()
    run_gpu_w8a8_qat_and_export(
        spec_name=args.spec,
        ckpt_path=args.ckpt,
        dataset_root=args.dataset_root,
        out_onnx=args.out_onnx,
        qat_steps=args.qat_steps,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
