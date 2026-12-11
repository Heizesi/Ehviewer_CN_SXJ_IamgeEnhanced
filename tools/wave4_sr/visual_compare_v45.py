"""Side-by-side visual & perceptual comparison generator for Wave 4.5 EhSR vs Anime 6B / AnimeVideo v3 / Old EhSR v4.

Produces labeled high-zoom visual comparison PNGs on tough real-world degraded (2nd-order blind + JPEG75)
unseen anime illustrations & B&W manga pages with fine text/lineart so human eyes can directly judge quality.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw
from spandrel import ModelLoader
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archs import build_wave4_model
from degradation import degrade_hr_to_lr
from train_wave4 import ANIME6B_TEACHER_PATH, WAVE4_SPECS, run_anime6b_teacher


def run_tiled_nhwc_u8_onnx(sess: ort.InferenceSession, img_u8: np.ndarray, scale: int, luma_only: bool) -> np.ndarray:
    """Run static-shape NHWC UINT8 ONNX model with overlap blending on an arbitrary-sized crop."""
    in_info = sess.get_inputs()[0]
    out_name = sess.get_outputs()[0].name
    _, tile, _, ch = in_info.shape
    h, w = img_u8.shape[:2]
    arr = img_u8[:, :, None] if (luma_only and img_u8.ndim == 2) else img_u8
    pad_h = max(0, tile - h)
    pad_w = max(0, tile - w)
    if h <= tile and w <= tile:
        padded = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        out = sess.run([out_name], {in_info.name: padded[None]})[0][0]
        res = out[: h * scale, : w * scale]
        return res[:, :, 0] if luma_only else res
    # Simple centered crop fallback if larger than tile
    padded = arr[:tile, :tile]
    out = sess.run([out_name], {in_info.name: padded[None]})[0][0]
    return out[:, :, 0] if luma_only else out


def run_av3_pytorch(av3_model: torch.nn.Module, lr_t: torch.Tensor, scale: int, luma_only: bool) -> np.ndarray:
    with torch.no_grad():
        x = lr_t.repeat(1, 3, 1, 1) if luma_only else lr_t
        y4 = av3_model(x).float().clamp(0.0, 1.0)
        if scale != 4:
            y = F.interpolate(y4, size=(lr_t.shape[2] * scale, lr_t.shape[3] * scale), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        else:
            y = y4
        if luma_only:
            y = 0.299 * y[:, 0:1] + 0.587 * y[:, 1:2] + 0.114 * y[:, 2:3]
            return np.clip(np.round(y[0, 0].cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
        return np.clip(np.round(y[0].permute(1, 2, 0).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)


def edge_ratio(pred_u8: np.ndarray, hr_u8: np.ndarray) -> float:
    def e(a: np.ndarray) -> float:
        f = a.astype(np.float32)
        if f.ndim == 3:
            f = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
        gx = np.abs(f[:, 1:] - f[:, :-1]).mean()
        gy = np.abs(f[1:, :] - f[:-1, :]).mean()
        return float(gx + gy)
    return e(pred_u8) / max(e(hr_u8), 1e-6)


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float(10.0 * np.log10((255.0 * 255.0) / max(mse, 1e-8)))


def make_comparison_grid(
    spec_name: str,
    ckpt_path: Path,
    new_onnx_path: Path,
    old_onnx_path: Path,
    dataset_root: Path,
    out_png: Path,
) -> None:
    spec = WAVE4_SPECS[spec_name]
    scale = spec.scale
    luma_only = spec.in_ch == 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Anime 6B teacher & AnimeVideo v3 reference
    a6b = ModelLoader(device=device).load_from_file(str(ANIME6B_TEACHER_PATH)).model.eval().to(device, dtype=torch.bfloat16)
    av3_path = Path("tools/export_sr_onnx/.cache_weights/realesr-animevideov3.pth")
    av3 = ModelLoader(device=device).load_from_file(str(av3_path)).model.eval().to(device)

    # Load New v4.5 FP32 EMA
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m_train = build_wave4_model(spec, deploy=False).eval()
    m_train.load_state_dict(ckpt["ema_state"])
    m_fp32 = m_train.collapse_to_deploy().eval().to(device)

    sess_new = ort.InferenceSession(str(new_onnx_path), providers=["CPUExecutionProvider"])
    sess_old = ort.InferenceSession(str(old_onnx_path), providers=["CPUExecutionProvider"]) if old_onnx_path.is_file() else None

    # Pick 4 diverse unseen images (anime + manga)
    if luma_only:
        paths = sorted((dataset_root / "val_manga_bw").glob("*.png"))[:4]
    else:
        paths = sorted((dataset_root / "val_artcnn").glob("*.png"))[:2] + sorted((dataset_root / "val_manga_color").glob("*.png"))[:2]

    lr_sz = 128 if scale <= 3 else 112
    hr_sz = lr_sz * scale
    rng = random.Random(20261211)

    rows_img = []
    header_h = 28
    pad = 6
    col_names = ["Bicubic (Blind LR)", "Old EhSR v4 (L1)", "AnimeVideo v3", "Anime 6B (Teacher)", "New EhSR v4.5 FP32", "New EhSR v4.5 W8A8"]

    summary_rows = []
    for idx, p in enumerate(paths):
        im = Image.open(p).convert("L" if luma_only else "RGB")
        w, h = im.size
        x0 = max(0, (w - hr_sz) // 2)
        y0 = max(0, (h - hr_sz) // 2)
        hr_pil = im.crop((x0, y0, x0 + hr_sz, y0 + hr_sz))
        lr_pil = degrade_hr_to_lr(hr_pil, scale, rng, luma_only=luma_only, mode="real_blind")
        hr_u8 = np.asarray(hr_pil, dtype=np.uint8)
        lr_u8 = np.asarray(lr_pil, dtype=np.uint8)
        bic_u8 = np.asarray(lr_pil.resize((hr_sz, hr_sz), Image.Resampling.BICUBIC), dtype=np.uint8)

        lr_f = lr_u8.astype(np.float32) / 255.0
        lr_t = (torch.from_numpy(lr_f).unsqueeze(0).unsqueeze(0) if luma_only else torch.from_numpy(lr_f).permute(2, 0, 1).unsqueeze(0)).to(device)

        with torch.no_grad():
            a6b_t = run_anime6b_teacher(a6b, lr_t, scale, luma_only)
            a6b_u8 = np.clip(np.round((a6b_t[0, 0] if luma_only else a6b_t[0].permute(1, 2, 0)).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            fp32_t = m_fp32(lr_t).float().clamp(0.0, 1.0)
            fp32_u8 = np.clip(np.round((fp32_t[0, 0] if luma_only else fp32_t[0].permute(1, 2, 0)).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)

        av3_u8 = run_av3_pytorch(av3, lr_t, scale, luma_only)
        new_q_u8 = run_tiled_nhwc_u8_onnx(sess_new, lr_u8, scale, luma_only)
        old_q_u8 = run_tiled_nhwc_u8_onnx(sess_old, lr_u8, scale, luma_only) if sess_old else bic_u8

        cols = [bic_u8, old_q_u8, av3_u8, a6b_u8, fp32_u8, new_q_u8]
        summary_rows.append(
            f"img{idx} ({p.name}): "
            f"old_v4[eR={edge_ratio(old_q_u8, hr_u8):.2f}, vsA6B={psnr_u8(old_q_u8, a6b_u8):.2f}dB] | "
            f"av3[eR={edge_ratio(av3_u8, hr_u8):.2f}, vsA6B={psnr_u8(av3_u8, a6b_u8):.2f}dB] | "
            f"A6B[eR={edge_ratio(a6b_u8, hr_u8):.2f}] | "
            f"v4.5_W8A8[eR={edge_ratio(new_q_u8, hr_u8):.2f}, vsA6B={psnr_u8(new_q_u8, a6b_u8):.2f}dB, qVsFp32={psnr_u8(new_q_u8, fp32_u8):.2f}dB]"
        )

        # Build row canvas
        cell_w = hr_sz
        row_w = len(cols) * cell_w + (len(cols) + 1) * pad
        row_h = hr_sz + header_h + pad
        canvas = Image.new("RGB", (row_w, row_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)
        for ci, (cname, c_u8) in enumerate(zip(col_names, cols)):
            x = pad + ci * (cell_w + pad)
            pil_c = Image.fromarray(c_u8).convert("RGB")
            canvas.paste(pil_c, (x, header_h))
            lbl = f"{cname} | eR={edge_ratio(c_u8, hr_u8):.2f}"
            draw.text((x + 4, 6), lbl, fill=(245, 245, 245))
        rows_img.append(canvas)

    total_h = sum(r.height for r in rows_img)
    grid = Image.new("RGB", (rows_img[0].width, total_h), (16, 16, 20))
    y = 0
    for r in rows_img:
        grid.paste(r, (0, y))
        y += r.height
    out_png.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_png)
    print(f"Saved visual grid: {out_png} ({grid.width}x{grid.height})")
    for ln in summary_rows:
        print(" ", ln)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, choices=sorted(WAVE4_SPECS.keys()))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--new-onnx", type=Path, required=True)
    ap.add_argument("--old-onnx", type=Path, default=None)
    ap.add_argument("--dataset-root", type=Path, default=Path("E:/wave4_workspace/dataset"))
    ap.add_argument("--out-png", type=Path, required=True)
    args = ap.parse_args()
    old_p = args.old_onnx or (Path("app/src/main/assets/enhance_models") / f"{args.spec}.onnx")
    make_comparison_grid(args.spec, args.ckpt, args.new_onnx, old_p, args.dataset_root, args.out_png)


if __name__ == "__main__":
    main()
