"""Head-to-head real-world SR benchmark comparing Wave 4 ONNX vs existing built-in ONNX models.

Evaluates on unseen real-world validation images (`val_artcnn` lossless anime PNGs & `val_manga_bw`
official Japanese manga PNGs) across both clean downscales and JPEG q75 compressed inputs:
- Y-PSNR (dB) on luminance (ITU-R BT.601)
- Sobel Edge Preservation Ratio
- Flat-Field White/Gray/Black MAE (/255)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from degradation import degrade_hr_to_lr

Image.MAX_IMAGE_PIXELS = None


def run_onnx_tile_eval(sess: ort.InferenceSession, lr_rgb_u8: np.ndarray) -> np.ndarray:
    """Run a single tile through any built-in or Wave 4 ONNX model (NHWC/NCHW, UINT8/FP16/FP32, 1ch/3ch)."""
    in_meta = sess.get_inputs()[0]
    shape = in_meta.shape
    is_nhwc = (shape[3] in (1, 3)) and (shape[1] not in (1, 3))
    is_luma = (shape[3] == 1) if is_nhwc else (shape[1] == 1)
    tile = int(shape[1] if is_nhwc else shape[2])

    assert lr_rgb_u8.shape[0] == tile and lr_rgb_u8.shape[1] == tile, f"Tile mismatch {lr_rgb_u8.shape} vs {tile}"

    if is_luma:
        # Match C++ vrhaddq_u8(vrhaddq_u8(r, b), g) exact identity on monochrome
        y = ((lr_rgb_u8[:, :, 0].astype(np.uint16) + 2 * lr_rgb_u8[:, :, 1].astype(np.uint16) + lr_rgb_u8[:, :, 2].astype(np.uint16) + 2) >> 2).astype(np.uint8)
        arr = y[None, :, :, None] if is_nhwc else y[None, None, :, :]
    else:
        arr = lr_rgb_u8[None, :, :, :] if is_nhwc else lr_rgb_u8.transpose(2, 0, 1)[None, :, :, :]

    if in_meta.type == "tensor(uint8)":
        feed = arr.astype(np.uint8)
    elif in_meta.type == "tensor(float16)":
        feed = (arr.astype(np.float32) / 255.0).astype(np.float16)
    else:
        feed = arr.astype(np.float32) / 255.0

    out = sess.run(None, {in_meta.name: feed})[0]
    if out.dtype == np.uint8:
        out_f = out.astype(np.float32)
    else:
        out_f = np.clip(out.astype(np.float32) * 255.0, 0.0, 255.0)

    if is_nhwc:
        out_hwc = out_f[0]
    else:
        out_hwc = out_f[0].transpose(1, 2, 0)

    if is_luma:
        out_hwc = np.repeat(out_hwc, 3, axis=2)
    return out_hwc


def rgb_to_y(img_hwc_255: np.ndarray) -> np.ndarray:
    return 0.299 * img_hwc_255[:, :, 0] + 0.587 * img_hwc_255[:, :, 1] + 0.114 * img_hwc_255[:, :, 2]


def y_psnr(a_hwc_255: np.ndarray, b_hwc_255: np.ndarray, shave: int = 8) -> float:
    ya = rgb_to_y(a_hwc_255[shave:-shave, shave:-shave])
    yb = rgb_to_y(b_hwc_255[shave:-shave, shave:-shave])
    mse = float(np.mean((ya - yb) ** 2))
    return 10.0 * math.log10((255.0 * 255.0) / max(mse, 1e-10))


def sobel_energy(img_hwc_255: np.ndarray, shave: int = 8) -> float:
    y = rgb_to_y(img_hwc_255[shave:-shave, shave:-shave])
    gx = y[1:-1, 2:] - y[1:-1, :-2]
    gy = y[2:, 1:-1] - y[:-2, 1:-1]
    return float(np.mean(np.sqrt(gx * gx + gy * gy + 1e-8)))


def eval_models(onnx_paths: list[Path], val_dir: Path, scale: int, max_images: int = 24, luma_input: bool = False) -> None:
    imgs = sorted(val_dir.glob("*.png"))[:max_images]
    assert imgs, f"No images in {val_dir}"

    # Pre-load sessions and determine common evaluation crop size matching each model's tile size
    sessions = []
    for p in onnx_paths:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
        sh = sess.get_inputs()[0].shape
        is_nhwc = (sh[3] in (1, 3)) and (sh[1] not in (1, 3))
        tile = int(sh[1] if is_nhwc else sh[2])
        sessions.append((p.name, sess, tile))

    # Build deterministic crops per tile size (evaluated on shared center `min_tile * scale` region so comparisons are apples-to-apples!)
    min_tile = min(t for _, _, t in sessions)
    eval_hr_side = min_tile * scale
    rng = random.Random(20261210)

    # Bicubic reference on the exact shared center `eval_hr_side`
    bic_clean, bic_jpg, hr_sobel = [], [], []
    prepared = []
    max_tile = max(t for _, _, t in sessions)
    need_hr = max_tile * scale

    for p in imgs:
        with Image.open(p) as raw:
            im = raw.convert("L").convert("RGB") if luma_input else raw.convert("RGB")
        w, h = im.size
        if w < need_hr or h < need_hr:
            s = max(need_hr / float(w), need_hr / float(h)) * 1.01
            im = im.resize((max(need_hr, int(round(w * s))), max(need_hr, int(round(h * s)))), Image.Resampling.LANCZOS)
            w, h = im.size
        x0 = (w - need_hr) // 2
        y0 = (h - need_hr) // 2
        hr_big = im.crop((x0, y0, x0 + need_hr, y0 + need_hr))
        lr_c_big = degrade_hr_to_lr(hr_big, scale, rng, luma_only=False, mode="clean")
        lr_j_big = degrade_hr_to_lr(hr_big, scale, rng, luma_only=False, mode="jpeg75")
        prepared.append((np.asarray(hr_big, dtype=np.float32), np.asarray(lr_c_big, dtype=np.uint8), np.asarray(lr_j_big, dtype=np.uint8)))

        # Center crop for bicubic baseline
        off_lr = (max_tile - min_tile) // 2
        off_hr = off_lr * scale
        hr_sub = np.asarray(hr_big, dtype=np.float32)[off_hr : off_hr + eval_hr_side, off_hr : off_hr + eval_hr_side]
        up_c = np.asarray(lr_c_big.crop((off_lr, off_lr, off_lr + min_tile, off_lr + min_tile)).resize((eval_hr_side, eval_hr_side), Image.Resampling.BICUBIC), dtype=np.float32)
        up_j = np.asarray(lr_j_big.crop((off_lr, off_lr, off_lr + min_tile, off_lr + min_tile)).resize((eval_hr_side, eval_hr_side), Image.Resampling.BICUBIC), dtype=np.float32)
        bic_clean.append(y_psnr(up_c, hr_sub))
        bic_jpg.append(y_psnr(up_j, hr_sub))
        hr_sobel.append(sobel_energy(hr_sub))

    ref_sobel = float(np.mean(hr_sobel))
    print(f"\n=== Real-World Eval ({val_dir.name}, N={len(prepared)}, scale={scale}x, shared_center={eval_hr_side}px) ===")
    print(f"{'Model':42s} | {'Clean Y-PSNR':>12s} | {'JPEG75 Y-PSNR':>13s} | {'EdgeRatio':>9s} | {'FlatMAE W/G/B':>15s}")
    print("-" * 102)
    print(f"{'Bicubic (baseline)':42s} | {np.mean(bic_clean):10.2f}dB | {np.mean(bic_jpg):11.2f}dB | {'-':>9s} | {'0.00/0.00/0.00':>15s}")

    for name, sess, tile in sessions:
        pc_list, pj_list, edge_list = [], [], []
        off_in = (max_tile - tile) // 2
        sub_off_out = ((tile - min_tile) // 2) * scale
        for hr_big, lr_c_big, lr_j_big in prepared:
            lr_c = lr_c_big[off_in : off_in + tile, off_in : off_in + tile]
            lr_j = lr_j_big[off_in : off_in + tile, off_in : off_in + tile]
            out_c = run_onnx_tile_eval(sess, lr_c)[sub_off_out : sub_off_out + eval_hr_side, sub_off_out : sub_off_out + eval_hr_side]
            out_j = run_onnx_tile_eval(sess, lr_j)[sub_off_out : sub_off_out + eval_hr_side, sub_off_out : sub_off_out + eval_hr_side]

            off_hr = ((max_tile - min_tile) // 2) * scale
            hr_sub = hr_big[off_hr : off_hr + eval_hr_side, off_hr : off_hr + eval_hr_side]
            pc_list.append(y_psnr(out_c, hr_sub))
            pj_list.append(y_psnr(out_j, hr_sub))
            edge_list.append(sobel_energy(out_c) / max(ref_sobel, 1e-6))

        fmaes = []
        for v in (255, 128, 0):
            fin = np.full((tile, tile, 3), v, dtype=np.uint8)
            fout = run_onnx_tile_eval(sess, fin)
            fmaes.append(float(np.mean(np.abs(fout - float(v)))))
        print(
            f"{name:42s} | {np.mean(pc_list):10.2f}dB | {np.mean(pj_list):11.2f}dB | "
            f"{np.mean(edge_list):9.3f} | {fmaes[0]:4.2f}/{fmaes[1]:4.2f}/{fmaes[2]:4.2f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", type=Path, required=True)
    ap.add_argument("--scale", type=int, required=True)
    ap.add_argument("--max-images", type=int, default=24)
    ap.add_argument("--luma-input", action="store_true")
    ap.add_argument("models", nargs="+", type=Path)
    args = ap.parse_args()
    eval_models(args.models, args.val_dir, args.scale, args.max_images, args.luma_input)


if __name__ == "__main__":
    main()
