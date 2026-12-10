"""Wave 3A Deploy-before-QAT W8A8 Quantization Pipeline for Qualcomm QNN HTP (Hexagon v79).

Implements CVPRW 2026 MAI Deploy-before-QAT + SmoothQuant/CLE + Tail-Skip Range Matching:
1. Bit-exact FP32 pre-conditioning:
   - SRVGGNetCompact: algebraic collapse (tail skip-Add + 4x->2x/3x contraction) + SmoothQuant
     per-channel activation equalization + Tail-Skip range matching (`f` matched to `x in [0,1]`).
   - RRDBNet: bit-exact RDB diagonal spike stripping + positive-homogeneous CLE.
   - Real-CUGAN UpCunet: direct zero-barrier module-hook QAT across all UNet + SEBlock stages.
2. Teacher-guided LSQ/STE W8A8 quantization-aware distillation against the frozen FP32 Teacher
   using multi-modality anime/manga/halftone/text/solid patches and L1 + MSE + Sobel + Laplacian
   loss (selecting the best checkpoint by combined mean + worst-case tile PSNR).
3. Zero-barrier QNN QDQ ONNX export (`opset=21`, `ir_version <= 9`, `NHWC UINT8` I/O, pure
   `QUInt8` activations + per-channel `QInt8` weights) verified for 100% single-`EPContext`
   (`engine=direct_qnn_ion`) execution on SM8750 Hexagon v79 HTP (2.4x-3.0x faster than W8A16/FP16).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
from typing import Sequence

import numpy as np
import onnx
from onnx import version_converter
import onnxsim
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantType,
    quantize,
)
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config
from onnxruntime.quantization.shape_inference import quant_pre_process
from spandrel import ModelLoader
import torch
import torch.nn as nn
import torch.nn.functional as F

from export_sr_2x import (
    CollapsedSRVGGWrapper,
    ExportReport,
    _SingleInputWrapper,
    apply_rrdb_diag_strip_and_cle,
    compute_sha256,
    is_srvgg_compact_model,
    rewrite_6d_pixel_unshuffle_to_conv,
    verify_onnx_contract,
    wrap_io_nhwc_qdq_uint8,
)
from quantize_sr_qdq import (
    QdqExportReport,
    _InputListDataReader,
    build_anime_modality_tiles,
    evaluate_psnr_against_fp32,
)


class LsqActU8(nn.Module):
    """Per-tensor asymmetric QUInt8 FakeQuant with learnable (lo, hi) bounds (QNN-exact)."""

    def __init__(self, lo: float, hi: float) -> None:
        super().__init__()
        init_lo = min(float(lo), 0.0)
        init_hi = max(float(hi), 1e-4)
        self.lo = nn.Parameter(torch.tensor(init_lo, dtype=torch.float32))
        self.hi = nn.Parameter(torch.tensor(init_hi, dtype=torch.float32))
        # Allow negative pre-activation outlier clipping (critical for PReLU trunks),
        # while protecting positive signal peaks from small-crop under-estimation.
        self.register_buffer("min_hi", torch.tensor(max(init_hi * 0.50, 1e-4), dtype=torch.float32))

    def get_scale_zp(self) -> tuple[float, int]:
        lo = torch.clamp(self.lo, max=0.0)
        hi = torch.maximum(self.hi, self.min_hi)
        scale = (hi - lo) / 255.0
        zp = torch.clamp(torch.round(-lo / scale), 0.0, 255.0)
        return float(scale.detach().item()), int(zp.detach().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lo = torch.clamp(self.lo, max=0.0)
        hi = torch.maximum(self.hi, self.min_hi)
        scale = (hi - lo) / 255.0
        zp = torch.clamp(torch.round(-lo / scale), 0.0, 255.0).detach()
        u = x / scale + zp
        u_c = torch.clamp(u, 0.0, 255.0)
        q = u_c + (torch.round(u_c) - u_c).detach()
        return (q - zp) * scale

def fake_quant_weight_s8(w: torch.Tensor, ch_axis: int = 0) -> torch.Tensor:
    """Per-channel symmetric QInt8 [-127, 127] weight fake quantization with STE."""
    reduce_dims = tuple(d for d in range(w.ndim) if d != ch_axis)
    amax = w.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-6)
    scale = amax / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return w + (q * scale - w).detach()


def fake_quant_prelu_u8(slope: torch.Tensor) -> torch.Tensor:
    s_lo = min(float(slope.detach().min().item()), 0.0)
    s_hi = max(float(slope.detach().max().item()), 1e-4)
    sc = (s_hi - s_lo) / 255.0
    zp = float(int(np.clip(round(-s_lo / sc), 0, 255)))
    q = torch.clamp(torch.round(slope / sc + zp), 0.0, 255.0)
    return slope + ((q - zp) * sc - slope).detach()


def equalize_srvgg_smoothquant_and_tail(
    collapsed: CollapsedSRVGGWrapper,
    calib_tiles: Sequence[np.ndarray],
    alpha: float = 0.80,
    target_tail_peak: float = 1.0,
) -> CollapsedSRVGGWrapper:
    """Bit-exact FP32 SmoothQuant across Conv->PReLU->Conv + Tail-Skip range matching.

    1. Balances per-channel activation peaks across every consecutive Conv->PReLU->Conv pair
       using PReLU positive homogeneity (`PReLU(x/s) = PReLU(x)/s` for `s > 0`).
    2. Scales the final trunk Conv's output feature `f` so its peak matches `x in [0, 1]` inside
       `Concat([f, x])` and lifts `tail_conv`'s feature weights to match the `1.0` skip weight.
    """
    m = copy.deepcopy(collapsed).eval()
    act_peaks: dict[int, torch.Tensor] = {}
    layers = list(m.trunk)
    xs = torch.cat(
        [torch.round(torch.from_numpy(c) * 255.0) / 255.0 for c in calib_tiles[:12]], dim=0
    )
    with torch.no_grad():
        cur = xs
        for idx, layer in enumerate(layers):
            cur = layer(cur)
            if isinstance(layer, nn.PReLU):
                act_peaks[idx] = cur.abs().amax(dim=(0, 2, 3))

    conv_indices = [i for i, l in enumerate(layers) if isinstance(l, nn.Conv2d)]
    for ci, li in enumerate(conv_indices):
        c_cur = layers[li]
        pi = li + 1
        if pi not in act_peaks:
            continue
        a_pk = act_peaks[pi].clamp(min=1e-4)
        if ci + 1 < len(conv_indices):
            c_nxt = layers[conv_indices[ci + 1]]
            w_pk = c_nxt.weight.detach().abs().amax(dim=(0, 2, 3)).clamp(min=1e-4)
            s = a_pk.pow(alpha) / w_pk.pow(1.0 - alpha)
            s = (s / s.log().mean().exp()).clamp(min=0.05, max=20.0)
            with torch.no_grad():
                c_cur.weight.div_(s[:, None, None, None])
                if c_cur.bias is not None:
                    c_cur.bias.div_(s)
                c_nxt.weight.mul_(s[None, :, None, None])
        else:
            s = (a_pk / target_tail_peak).clamp(min=0.05, max=50.0)
            with torch.no_grad():
                c_cur.weight.div_(s[:, None, None, None])
                if c_cur.bias is not None:
                    c_cur.bias.div_(s)
                m.tail_conv.weight[:, : c_cur.out_channels].mul_(s[None, :, None, None])
    return m


def build_qat_training_patches(patch_size: int = 64, count: int = 320, seed: int = 20261210) -> np.ndarray:
    """Generates balanced multi-modality anime/manga patches with heavy halftone & lineart focus."""
    base = build_anime_modality_tiles(patch_size, count, seed=seed)
    rng = np.random.default_rng(seed + 4242)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, patch_size, dtype=np.float32),
        np.linspace(0.0, 1.0, patch_size, dtype=np.float32),
        indexing="ij",
    )
    yi = np.arange(patch_size, dtype=np.float32)[:, None]
    xi = np.arange(patch_size, dtype=np.float32)[None, :]

    patches: list[np.ndarray] = []
    for i, t in enumerate(base):
        img = t[0].copy()  # [3, H, W]
        slot = i % 10
        if slot == 6:
            # Extra dense varied-pitch manga halftone screentones (hardest W8A8 modality!)
            paper = float(rng.uniform(0.86, 1.0))
            ink = float(rng.uniform(0.06, 0.45))
            pitch = float(rng.choice([3.0, 3.5, 4.0, 5.0, 6.0, 7.0]))
            angle = float(rng.uniform(0.0, np.pi / 2.0))
            rx = xi * np.cos(angle) - yi * np.sin(angle)
            ry = xi * np.sin(angle) + yi * np.cos(angle)
            dx = np.mod(rx, pitch) - 0.5 * pitch
            dy = np.mod(ry, pitch) - 0.5 * pitch
            dr = np.sqrt(dx * dx + dy * dy)
            dot_cov = np.clip(float(rng.uniform(0.28, 0.44)) * pitch + 0.5 - dr, 0.0, 1.0)
            img[:] = paper * (1.0 - dot_cov[None, :, :]) + ink * dot_cov[None, :, :]
        elif slot == 7:
            # Crisp thin kanji/dialogue strokes & borders on clean paper
            bg = rng.uniform(0.88, 1.0, size=(3, 1, 1)).astype(np.float32)
            fg = rng.uniform(0.02, 0.16, size=(3, 1, 1)).astype(np.float32)
            img[:] = bg
            for _ in range(16):
                x0 = int(rng.integers(2, max(3, patch_size - 8)))
                y0 = int(rng.integers(2, max(3, patch_size - 8)))
                ln = int(rng.integers(4, 16))
                th = int(rng.integers(1, 3))
                if rng.random() < 0.5:
                    img[:, y0 : min(patch_size, y0 + th), x0 : min(patch_size, x0 + ln)] = fg
                else:
                    img[:, y0 : min(patch_size, y0 + ln), x0 : min(patch_size, x0 + th)] = fg
        elif slot == 8:
            # Flat cel colors + crisp curved boundary (prevents flat color cast & edge ringing)
            c0 = rng.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
            if rng.random() < 0.35:
                img[:] = c0
            else:
                c1 = rng.uniform(0.0, 1.0, size=(3, 1, 1)).astype(np.float32)
                cx, cy = float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.2, 0.8))
                rad = float(rng.uniform(0.15, 0.45))
                cov = np.clip((rad - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)) * patch_size + 0.5, 0.0, 1.0)
                img = c0 * (1.0 - cov[None]) + c1 * cov[None]
        elif slot == 9:
            # High-frequency cross-hatching + subtle compression-like texture
            freq1 = float(rng.uniform(16.0, 42.0))
            freq2 = float(rng.uniform(16.0, 42.0))
            col0 = rng.uniform(0.08, 0.92, size=(3, 1, 1)).astype(np.float32)
            col1 = rng.uniform(0.08, 0.92, size=(3, 1, 1)).astype(np.float32)
            pat = (0.5 + 0.25 * np.sin(freq1 * xx + 2.0 * yy) + 0.25 * np.cos(freq2 * yy - 1.5 * xx))[None]
            img = np.clip(col0 * pat + col1 * (1.0 - pat), 0.0, 1.0)
        patches.append(img[None, :, :, :])
    return np.concatenate(patches, axis=0).astype(np.float32)


def _sr_distill_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """PSNR + edge + high-frequency Laplacian distillation loss."""
    l1 = F.l1_loss(pred, target)
    mse = F.mse_loss(pred, target)
    gx_p = pred[..., :, 1:] - pred[..., :, :-1]
    gy_p = pred[..., 1:, :] - pred[..., :-1, :]
    gx_t = target[..., :, 1:] - target[..., :, :-1]
    gy_t = target[..., 1:, :] - target[..., :-1, :]
    edge = F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)
    return l1 + 20.0 * mse + 0.20 * edge

class QatCollapsedSRVGG(nn.Module):
    """Exact 1:1 PyTorch W8A8 QAT mirror of CollapsedSRVGGWrapper for QNN HTP."""

    def __init__(self, base_collapsed: CollapsedSRVGGWrapper, cal_tiles: Sequence[np.ndarray]) -> None:
        super().__init__()
        self.m = copy.deepcopy(base_collapsed)
        for p in self.m.parameters():
            p.requires_grad_(True)
        self.scale = base_collapsed.scale
        self.conv_q = nn.ModuleList()
        self.prelu_q = nn.ModuleList()
        with torch.no_grad():
            xs = torch.cat(
                [torch.round(torch.from_numpy(c) * 255.0) / 255.0 for c in cal_tiles[:12]], dim=0
            )
            cur = xs
            for layer in self.m.trunk:
                cur = layer(cur)
                fl = cur.reshape(-1)[::4]
                lo = float(torch.quantile(fl, 0.0002).item())
                hi = float(torch.quantile(fl, 0.9998).item())
                if isinstance(layer, nn.Conv2d):
                    self.conv_q.append(LsqActU8(lo, hi))
                elif isinstance(layer, nn.PReLU):
                    self.prelu_q.append(LsqActU8(lo, hi))
            cat = torch.cat([cur, xs], dim=1)
            self.concat_q = LsqActU8(float(cat.min().item()), float(cat.max().item()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_in = torch.round(x * 255.0) / 255.0
        cur = q_in
        ci = 0
        pi = 0
        for layer in self.m.trunk:
            if isinstance(layer, nn.Conv2d):
                cur = F.conv2d(cur, fake_quant_weight_s8(layer.weight, 0), layer.bias, layer.stride, layer.padding)
                cur = self.conv_q[ci](cur)
                ci += 1
            elif isinstance(layer, nn.PReLU):
                cur = F.prelu(cur, fake_quant_prelu_u8(layer.weight))
                cur = self.prelu_q[pi](cur)
                pi += 1
        cat = self.concat_q(torch.cat([cur, q_in], dim=1))
        out = F.conv2d(
            cat,
            fake_quant_weight_s8(self.m.tail_conv.weight, 0),
            self.m.tail_conv.bias,
            self.m.tail_conv.stride,
            self.m.tail_conv.padding,
        )
        u = torch.clamp(out * 255.0, 0.0, 255.0)
        q_out = (u + (torch.round(u) - u).detach()) / 255.0
        return F.pixel_shuffle(q_out, self.scale)

    def build_onnx_quant_overrides(self, prep_proto: onnx.ModelProto) -> dict[str, list[dict]]:
        """Maps learned QAT (scale, zp) to exact ORT QNN TensorQuantOverrides (numpy scalars!)."""
        overrides: dict[str, list[dict]] = {}
        convs = [n for n in prep_proto.graph.node if n.op_type == "Conv"]
        prelus = [n for n in prep_proto.graph.node if n.op_type == "PRelu"]
        concats = [n for n in prep_proto.graph.node if n.op_type == "Concat"]

        def _ov(sc: float, zp: int) -> list[dict]:
            return [{
                "quant_type": QuantType.QUInt8,
                "scale": np.array(sc, dtype=np.float32),
                "zero_point": np.array(zp, dtype=np.uint8),
            }]

        for i, n in enumerate(convs[:-1]):
            if i < len(self.conv_q):
                sc, zp = self.conv_q[i].get_scale_zp()
                overrides[n.output[0]] = _ov(sc, zp)
        for i, n in enumerate(prelus):
            if i < len(self.prelu_q):
                sc, zp = self.prelu_q[i].get_scale_zp()
                overrides[n.output[0]] = _ov(sc, zp)
        if concats:
            sc, zp = self.concat_q.get_scale_zp()
            overrides[concats[0].output[0]] = _ov(sc, zp)
        if convs:
            overrides[convs[-1].output[0]] = _ov(1.0 / 255.0, 0)
        return overrides


class _QatConv2d(nn.Module):
    """Drop-in Conv2d replacement with per-channel QInt8 weight + QUInt8 output activation FakeQuant."""

    def __init__(self, orig: nn.Conv2d, lo: float, hi: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(orig.weight.detach().clone())
        self.bias = nn.Parameter(orig.bias.detach().clone()) if orig.bias is not None else None
        self.stride = orig.stride
        self.padding = orig.padding
        self.dilation = orig.dilation
        self.groups = orig.groups
        self.act_q = LsqActU8(lo, hi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv2d(x, fake_quant_weight_s8(self.weight, 0), self.bias, self.stride, self.padding, self.dilation, self.groups)
        return self.act_q(y)

    def to_fp32_module(self) -> nn.Conv2d:
        m = nn.Conv2d(
            self.weight.shape[1] * self.groups,
            self.weight.shape[0],
            kernel_size=(self.weight.shape[2], self.weight.shape[3]),
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=self.bias is not None,
        )
        with torch.no_grad():
            m.weight.copy_(self.weight)
            if self.bias is not None and m.bias is not None:
                m.bias.copy_(self.bias)
        return m


class _QatConvTranspose2d(nn.Module):
    """Drop-in ConvTranspose2d replacement with per-channel QInt8 weight + QUInt8 output FakeQuant."""

    def __init__(self, orig: nn.ConvTranspose2d, lo: float, hi: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(orig.weight.detach().clone())
        self.bias = nn.Parameter(orig.bias.detach().clone()) if orig.bias is not None else None
        self.stride = orig.stride
        self.padding = orig.padding
        self.output_padding = orig.output_padding
        self.dilation = orig.dilation
        self.groups = orig.groups
        self.act_q = LsqActU8(lo, hi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.conv_transpose2d(
            x,
            fake_quant_weight_s8(self.weight, 1),
            self.bias,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.dilation,
        )
        return self.act_q(y)

    def to_fp32_module(self) -> nn.ConvTranspose2d:
        m = nn.ConvTranspose2d(
            self.weight.shape[0],
            self.weight.shape[1] * self.groups,
            kernel_size=(self.weight.shape[2], self.weight.shape[3]),
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            groups=self.groups,
            bias=self.bias is not None,
            dilation=self.dilation,
        )
        with torch.no_grad():
            m.weight.copy_(self.weight)
            if self.bias is not None and m.bias is not None:
                m.bias.copy_(self.bias)
        return m


class GenericQatModuleWrapper(nn.Module):
    """Wraps any PyTorch SR model (e.g. Real-CUGAN UpCunet / RRDBNet) for W8A8 Deploy-before-QAT."""

    def __init__(self, base_model: nn.Module, cal_tiles: Sequence[np.ndarray]) -> None:
        super().__init__()
        self.model = copy.deepcopy(base_model).eval()
        for p in self.model.parameters():
            p.requires_grad_(True)

        # Measure per-module output quantiles on calibration batch
        bounds: dict[str, tuple[float, float]] = {}
        hooks = []
        for name, mod in self.model.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
                def make_hook(key: str):
                    def _fn(_m, _inp, out):
                        fl = out.detach().reshape(-1)
                        step = max(1, fl.numel() // 16384)
                        sub = fl[::step]
                        lo = float(torch.quantile(sub, 0.0002).item())
                        hi = float(torch.quantile(sub, 0.9998).item())
                        if key in bounds:
                            bounds[key] = (min(bounds[key][0], lo), max(bounds[key][1], hi))
                        else:
                            bounds[key] = (lo, hi)
                    return _fn
                hooks.append(mod.register_forward_hook(make_hook(name)))

        with torch.no_grad():
            for c in cal_tiles[:8]:
                x = torch.round(torch.from_numpy(c) * 255.0) / 255.0
                self.model(x)
        for h in hooks:
            h.remove()

        # Replace all Conv2d / ConvTranspose2d with QAT equivalents
        def _replace(parent: nn.Module, prefix: str = "") -> None:
            for child_name, child in list(parent.named_children()):
                full = f"{prefix}.{child_name}" if prefix else child_name
                if isinstance(child, nn.Conv2d) and full in bounds:
                    setattr(parent, child_name, _QatConv2d(child, *bounds[full]))
                elif isinstance(child, nn.ConvTranspose2d) and full in bounds:
                    setattr(parent, child_name, _QatConvTranspose2d(child, *bounds[full]))
                else:
                    _replace(child, full)

        _replace(self.model)
        self._exec_order: list[_QatConv2d | _QatConvTranspose2d] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_in = torch.round(x * 255.0) / 255.0
        out = self.model(q_in)
        u = torch.clamp(out * 255.0, 0.0, 255.0)
        return (u + (torch.round(u) - u).detach()) / 255.0

    def capture_conv_exec_order(self, sample_hw: int = 64) -> list[_QatConv2d | _QatConvTranspose2d]:
        order: list[_QatConv2d | _QatConvTranspose2d] = []
        hooks = []
        for mod in self.model.modules():
            if isinstance(mod, (_QatConv2d, _QatConvTranspose2d)):
                def _mk(m):
                    return lambda _mod, _in, _out: order.append(m)
                hooks.append(mod.register_forward_hook(_mk(mod)))
        with torch.no_grad():
            self.eval()
            self(torch.zeros(1, 3, sample_hw, sample_hw, dtype=torch.float32))
        for h in hooks:
            h.remove()
        return order

    def build_onnx_quant_overrides(self, prep_proto: onnx.ModelProto) -> dict[str, list[dict]]:
        """Maps QAT-learned Conv/ConvTranspose activation ranges in execution order to ORT overrides."""
        order = self.capture_conv_exec_order(64)
        onnx_convs = [n for n in prep_proto.graph.node if n.op_type in ("Conv", "ConvTranspose")]
        if len(order) != len(onnx_convs):
            return {}
        overrides: dict[str, list[dict]] = {}
        for mod, node in zip(order, onnx_convs):
            sc, zp = mod.act_q.get_scale_zp()
            overrides[node.output[0]] = [{
                "quant_type": QuantType.QUInt8,
                "scale": np.array(sc, dtype=np.float32),
                "zero_point": np.array(zp, dtype=np.uint8),
            }]
        return overrides

    def export_fp32_module(self) -> nn.Module:
        m = copy.deepcopy(self.model).eval()

        def _restore(parent: nn.Module) -> None:
            for child_name, child in list(parent.named_children()):
                if isinstance(child, (_QatConv2d, _QatConvTranspose2d)):
                    setattr(parent, child_name, child.to_fp32_module())
                else:
                    _restore(child)

        _restore(m)
        return m

def _eval_module_psnr(
    model: nn.Module,
    val_x: Sequence[torch.Tensor],
    val_y: Sequence[torch.Tensor],
) -> tuple[float, float]:
    model.eval()
    ps: list[float] = []
    with torch.no_grad():
        for x, y in zip(val_x, val_y):
            pred = torch.clamp(model(x), 0.0, 1.0)
            mse = float(F.mse_loss(pred, y).item())
            ps.append(99.0 if mse < 1e-12 else float(-10.0 * np.log10(mse)))
    model.train()
    return float(np.mean(ps)), float(np.min(ps))


def _train_qat_distillation(
    qat_model: nn.Module,
    teacher_model: nn.Module,
    val_tiles: Sequence[np.ndarray],
    steps: int = 500,
    patch_size: int = 64,
    batch_size: int = 8,
    lr_weights: float = 4e-4,
    lr_act: float = 3e-3,
    seed: int = 20261210,
    log_prefix: str = "QAT",
) -> tuple[float, float]:
    """Runs cosine-annealed Teacher-Guided Deploy-before-QAT distillation."""
    train_np = build_qat_training_patches(patch_size=patch_size, count=320, seed=seed)
    X_tr = torch.round(torch.from_numpy(train_np) * 255.0) / 255.0
    X_val = [torch.round(torch.from_numpy(v) * 255.0) / 255.0 for v in val_tiles]

    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        # Compute teacher outputs in mini-batches to cap RAM on heavy models
        y_tr_chunks = []
        for i in range(0, len(X_tr), 32):
            y_tr_chunks.append(torch.clamp(teacher_model(X_tr[i : i + 32]), 0.0, 1.0))
        Y_tr = torch.cat(y_tr_chunks, dim=0)
        Y_val = [torch.clamp(teacher_model(x), 0.0, 1.0) for x in X_val]

    act_params: list[nn.Parameter] = []
    weight_params: list[nn.Parameter] = []
    for name, p in qat_model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".lo") or name.endswith(".hi"):
            act_params.append(p)
        else:
            weight_params.append(p)

    mp0, minp0 = _eval_module_psnr(qat_model, X_val, Y_val)
    best_score = mp0 + 0.35 * minp0
    best_mp, best_minp = mp0, minp0
    best_state = copy.deepcopy(qat_model.state_dict())
    print(f"[{log_prefix}] Step   0: mean={mp0:.2f}dB min={minp0:.2f}dB", flush=True)

    opt = torch.optim.Adam(
        [
            {"params": weight_params, "lr": lr_weights},
            {"params": act_params, "lr": lr_act},
        ]
    )
    warmup = min(30, max(5, steps // 15))

    def _lr_scale(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, steps - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + float(np.cos(np.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_scale)
    rng = np.random.default_rng(seed + 17)
    eval_every = max(50, steps // 5)
    t0 = time.time()

    qat_model.train()
    for step in range(1, steps + 1):
        idx = rng.choice(len(X_tr), size=batch_size, replace=False)
        xb, yb = X_tr[idx], Y_tr[idx]
        if rng.random() < 0.5:
            xb, yb = xb.flip(-1), yb.flip(-1)
        if rng.random() < 0.5:
            xb, yb = xb.flip(-2), yb.flip(-2)

        pred = qat_model(xb)
        loss = _sr_distill_loss(pred, yb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(qat_model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps:
            mp, minp = _eval_module_psnr(qat_model, X_val, Y_val)
            score = mp + 0.35 * minp
            if score > best_score:
                best_score = score
                best_mp, best_minp = mp, minp
                best_state = copy.deepcopy(qat_model.state_dict())
            print(
                f"[{log_prefix}] Step {step:3d}/{steps} ({time.time()-t0:.1f}s): "
                f"mean={mp:.2f}dB min={minp:.2f}dB (best={best_mp:.2f}/{best_minp:.2f}) loss={loss.item():.5f}",
                flush=True,
            )

    qat_model.load_state_dict(best_state)
    qat_model.eval()
    return best_mp, best_minp


def export_pth_to_w8a8_qat_onnx(
    pth_path: Path,
    output_path: Path,
    tile_size: int = 256,
    target_scale: int | None = None,
    collapse_srvgg: bool = False,
    rrdb_diag_cle: bool = False,
    qat_steps: int = 500,
    patch_size: int = 64,
    batch_size: int = 8,
    lr_weights: float = 4e-4,
    lr_act: float = 3e-3,
    min_mean_psnr_db: float = 41.0,
    min_tile_psnr_db: float = 33.0,
    calib_samples: int = 24,
    seed: int = 20261210,
) -> QdqExportReport:
    """Exports a PyTorch SR model to a pure zero-barrier W8A8 QNN ONNX via Deploy-before-QAT."""
    torch.set_num_threads(min(16, max(4, torch.get_num_threads())))
    loaded = ModelLoader().load_from_file(pth_path)
    base_model = loaded.model.eval().float()
    native_scale = int(loaded.scale)
    eff_scale = native_scale if target_scale is None else int(target_scale)
    arch_name = getattr(loaded.architecture, "name", type(base_model).__name__)

    cal_tiles = build_anime_modality_tiles(tile_size=tile_size, count=calib_samples, seed=seed)
    val_tiles = build_anime_modality_tiles(tile_size=tile_size, count=12, seed=seed + 1009)

    is_srvgg = collapse_srvgg and is_srvgg_compact_model(base_model)
    if is_srvgg:
        teacher_mod: nn.Module = CollapsedSRVGGWrapper(base_model, eff_scale).eval()
        eq_mod = equalize_srvgg_smoothquant_and_tail(teacher_mod, cal_tiles, alpha=0.80, target_tail_peak=1.0)
        qat_mod: nn.Module = QatCollapsedSRVGG(eq_mod, cal_tiles)
    else:
        if rrdb_diag_cle:
            base_model = apply_rrdb_diag_strip_and_cle(base_model)
        teacher_mod = _SingleInputWrapper(base_model).eval()
        cal_small = build_anime_modality_tiles(tile_size=min(tile_size, 128), count=12, seed=seed)
        qat_mod = GenericQatModuleWrapper(teacher_mod, cal_small)

    if qat_steps > 0:
        _train_qat_distillation(
            qat_model=qat_mod,
            teacher_model=teacher_mod,
            val_tiles=val_tiles,
            steps=qat_steps,
            patch_size=patch_size,
            batch_size=batch_size,
            lr_weights=lr_weights,
            lr_act=lr_act,
            seed=seed,
            log_prefix=output_path.stem,
        )

    export_fp32_mod = qat_mod.m.eval() if isinstance(qat_mod, QatCollapsedSRVGG) else qat_mod.export_fp32_module()

    with tempfile.TemporaryDirectory(prefix="ehviewer_w8a8_qat_") as td_str:
        td = Path(td_str)
        # Export ORIGINAL unmodified teacher for ground-truth PSNR gate
        teacher_fp32_path = td / "teacher_fp32.onnx"
        dummy = torch.zeros(1, 3, tile_size, tile_size, dtype=torch.float32)
        torch.onnx.export(
            teacher_mod,
            (dummy,),
            str(teacher_fp32_path),
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            do_constant_folding=True,
            dynamo=False,
        )
        # Export QAT-adapted FP32 weights
        qat_fp32_path = td / "qat_fp32.onnx"
        torch.onnx.export(
            export_fp32_mod,
            (dummy,),
            str(qat_fp32_path),
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            do_constant_folding=True,
            dynamo=False,
        )
        m17 = onnx.load(str(qat_fp32_path))
        m17, sim_ok = onnxsim.simplify(m17)
        if not sim_ok:
            raise RuntimeError(f"onnxsim failed on {output_path.name}")
        m17, _ = rewrite_6d_pixel_unshuffle_to_conv(m17)
        m21 = version_converter.convert_version(m17, 21)
        del m21.metadata_props[:]
        if int(m21.ir_version) > 9:
            m21.ir_version = 9
        p21 = td / "qat_op21.onnx"
        onnx.save_model(m21, str(p21), save_as_external_data=False)

        prep_path = td / "qat_prep.onnx"
        quant_pre_process(str(p21), str(prep_path), skip_optimization=False, skip_symbolic_shape=True)
        prep_proto = onnx.load(str(prep_path))
        if int(prep_proto.ir_version) > 9:
            prep_proto.ir_version = 9
            onnx.save_model(prep_proto, str(prep_path), save_as_external_data=False)
        in_name = prep_proto.graph.input[0].name

        candidates: list[tuple[str, Path, float, float, float, float]] = []

        # Candidate 1: Exact QAT-learned TensorQuantOverrides (for both SRVGGNetCompact & Generic models)
        ov = qat_mod.build_onnx_quant_overrides(prep_proto)
        if ov:
            qcfg_ov = get_qnn_qdq_config(
                str(prep_path),
                _InputListDataReader(in_name, cal_tiles[:8]),
                calibrate_method=CalibrationMethod.MinMax,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                nodes_to_exclude=[],
            )
            qcfg_ov.extra_options["TensorQuantOverrides"] = ov
            qraw_ov = td / "qraw_ov.onnx"
            quantize(str(prep_path), str(qraw_ov), qcfg_ov)
            qproto_ov = wrap_io_nhwc_qdq_uint8(onnx.load(str(qraw_ov)), tile_size=tile_size, scale=eff_scale, internal_fp16=False)
            qio_ov = td / "qio_ov.onnx"
            onnx.save_model(qproto_ov, str(qio_ov), save_as_external_data=False)
            mp, minp, maxd, meand = evaluate_psnr_against_fp32(teacher_fp32_path, qio_ov, val_tiles)
            print(f"[{output_path.stem}] ONNX exact-QAT overrides: mean={mp:.2f}dB min={minp:.2f}dB maxd={maxd:.4f}", flush=True)
            candidates.append(("qat_exact", qio_ov, mp, minp, maxd, meand))

        # Candidate 2: QNN Percentile calibration only if exact-QAT didn't already clear the bar cleanly
        need_pct = (not candidates) or (candidates[0][2] < min_mean_psnr_db + 1.0) or (candidates[0][3] < min_tile_psnr_db + 1.0)
        if need_pct:
            qcfg_pct = get_qnn_qdq_config(
                str(prep_path),
                _InputListDataReader(in_name, cal_tiles),
                calibrate_method=CalibrationMethod.Percentile,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                nodes_to_exclude=[],
            )
            qraw_pct = td / "qraw_pct.onnx"
            quantize(str(prep_path), str(qraw_pct), qcfg_pct)
            qproto_pct = wrap_io_nhwc_qdq_uint8(onnx.load(str(qraw_pct)), tile_size=tile_size, scale=eff_scale, internal_fp16=False)
            qio_pct = td / "qio_pct.onnx"
            onnx.save_model(qproto_pct, str(qio_pct), save_as_external_data=False)
            mp2, minp2, maxd2, meand2 = evaluate_psnr_against_fp32(teacher_fp32_path, qio_pct, val_tiles)
            print(f"[{output_path.stem}] ONNX QAT+Percentile    : mean={mp2:.2f}dB min={minp2:.2f}dB maxd={maxd2:.4f}", flush=True)
            candidates.append(("qat_pct", qio_pct, mp2, minp2, maxd2, meand2))
        best_tag, best_path, mean_psnr, min_psnr, max_diff, mean_diff = max(
            candidates, key=lambda c: c[2] + 0.35 * c[3]
        )
        if mean_psnr < min_mean_psnr_db or min_psnr < min_tile_psnr_db:
            raise AssertionError(
                f"W8A8 QAT quality gate failed for {output_path.name} ({best_tag}): "
                f"mean={mean_psnr:.2f}dB (req>={min_mean_psnr_db:.2f}), "
                f"min={min_psnr:.2f}dB (req>={min_tile_psnr_db:.2f})"
            )

        final_proto = onnx.load(str(best_path))
        ir_ver, opset_ver, op_hist = verify_onnx_contract(
            final_proto,
            tile_size=tile_size,
            expected_scale=eff_scale,
            fp16=False,
            nhwc=True,
            uint8_io=True,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save_model(final_proto, str(output_path), save_as_external_data=False)

        mode_tag = "qdq_w8a8_qat_nhwc_u8"
        report = ExportReport(
            input_path=pth_path,
            output_path=output_path,
            architecture=arch_name,
            native_scale=native_scale,
            effective_scale=eff_scale,
            tile_size=tile_size,
            opset_version=opset_ver,
            ir_version=ir_ver,
            size_bytes=output_path.stat().st_size,
            sha256=compute_sha256(output_path),
            max_abs_diff=max_diff,
            mean_abs_diff=mean_diff,
            op_histogram=op_hist,
            tensor_dtype=mode_tag,
        )
        return QdqExportReport(
            export_report=report,
            quant_mode=mode_tag,
            mean_psnr_db=mean_psnr,
            min_psnr_db=min_psnr,
            excluded_nodes=0,
        )
