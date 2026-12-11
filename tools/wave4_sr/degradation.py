"""Real-world Anime & Manga 2nd-order blind degradation (Real-ESRGAN style) for Wave 4.5 SR training.

Simulates the full spectrum of real E-Hentai / Pixiv / Twitter / Web-ripped / Tankobon manga sources:
- 20% clean digital downscales (Bicubic / Lanczos / Area / Bilinear) so clean art stays artifact-free
- 45% 1st-order web compression (blur or sinc ringing -> random resize -> JPEG q45-95 / WebP q50-95 + noise)
- 35% Real-ESRGAN 2nd-order blind degradation (two-stage blur/sinc + intermediate scale + double JPEG/WebP)
"""

from __future__ import annotations

import io
import math
import random
from functools import lru_cache

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import convolve
from scipy.special import j1

RESIZE_KERNELS = (
    Image.Resampling.BICUBIC,
    Image.Resampling.LANCZOS,
    Image.Resampling.BILINEAR,
    Image.Resampling.BOX,
)


@lru_cache(maxsize=64)
def _sinc_kernel_2d(kernel_size: int, omega_bucket: int) -> np.ndarray:
    """2D circular windowed sinc kernel (Real-ESRGAN ringing/overshoot filter)."""
    omega = (omega_bucket / 100.0) * math.pi
    half = (kernel_size - 1) / 2.0
    ax = np.arange(kernel_size, dtype=np.float32) - half
    xx, yy = np.meshgrid(ax, ax)
    rr = np.sqrt(xx * xx + yy * yy)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (omega / (2.0 * math.pi * rr)) * j1(omega * rr)
    k[rr == 0] = (omega * omega) / (4.0 * math.pi)
    k = k.astype(np.float32)
    s = float(k.sum())
    if abs(s) > 1e-6:
        k /= s
    return k


def _apply_sinc_ringing(img: Image.Image, rng: random.Random) -> Image.Image:
    ksize = rng.choice([5, 7])
    omega_bucket = rng.randint(45, 88)
    kernel = _sinc_kernel_2d(ksize, omega_bucket)
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 2:
        out = convolve(arr, kernel, mode="nearest")
    else:
        out = np.empty_like(arr)
        for c in range(arr.shape[2]):
            out[:, :, c] = convolve(arr[:, :, c], kernel, mode="nearest")
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode=img.mode)


def _compress_img(img: Image.Image, fmt: str, quality: int, luma_only: bool, rng: random.Random) -> Image.Image:
    buf = io.BytesIO()
    if fmt == "JPEG":
        sub = 0 if luma_only else rng.choice([0, 2, 2])
        img.save(buf, format="JPEG", quality=quality, subsampling=sub)
    else:
        img.save(buf, format="WEBP", quality=quality, method=1)
    buf.seek(0)
    out = Image.open(buf)
    return out.convert("L") if luma_only else out.convert("RGB")


def _add_noise(img: Image.Image, sigma: float, rng: random.Random, luma_only: bool) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    if not luma_only and rng.random() < 0.45:
        # Grayscale/correlated luminance noise (common in manga scans & anime caps)
        n = np_rng.normal(0.0, sigma, size=(arr.shape[0], arr.shape[1], 1)).astype(np.float32)
    else:
        n = np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + n, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L" if luma_only else "RGB")


def sample_informative_hr_crop(
    img: Image.Image,
    hr_size: int,
    rng: random.Random,
    max_tries: int = 8,
    min_std: float = 10.0,
) -> Image.Image:
    """Randomly crop an `hr_size x hr_size` patch, preferring patches with edges/text over flat white margins."""
    w, h = img.size
    if w < hr_size or h < hr_size:
        scale = max(hr_size / float(w), hr_size / float(h)) * 1.02
        img = img.resize((max(hr_size, int(round(w * scale))), max(hr_size, int(round(h * scale)))), Image.Resampling.LANCZOS)
        w, h = img.size

    best_crop = None
    best_score = -1.0
    for _ in range(max_tries):
        x0 = rng.randint(0, w - hr_size)
        y0 = rng.randint(0, h - hr_size)
        crop = img.crop((x0, y0, x0 + hr_size, y0 + hr_size))
        arr = np.asarray(crop, dtype=np.float32)
        if arr.ndim == 3:
            g = 0.25 * arr[:, :, 0] + 0.50 * arr[:, :, 1] + 0.25 * arr[:, :, 2]
        else:
            g = arr
        std = float(g.std())
        if std >= min_std:
            gx = np.abs(g[:, 1:] - g[:, :-1]).mean()
            gy = np.abs(g[1:, :] - g[:-1, :]).mean()
            score = std + 2.5 * float(gx + gy)
            if score >= 28.0 or rng.random() < 0.25:
                return crop
            if score > best_score:
                best_score = score
                best_crop = crop
        elif std > best_score:
            best_score = std
            best_crop = crop
    return best_crop if best_crop is not None else img.crop((0, 0, hr_size, hr_size))


def degrade_hr_to_lr(
    hr_img: Image.Image,
    scale: int,
    rng: random.Random,
    luma_only: bool = False,
    mode: str = "realesrgan",
) -> Image.Image:
    """Synthesize realistic LR image from clean lossless HR patch (`hr_size // scale`).

    `mode`:
      - "clean": clean bicubic downscale
      - "jpeg75": bicubic + JPEG q75
      - "real_blind": deterministic Real-ESRGAN 2nd-order blind eval degradation (blur + resize + JPEG + resize + JPEG)
      - "realesrgan" / "mixed": 20% clean / 45% 1st-order web / 35% 2nd-order Real-ESRGAN blind degradation
    """
    hr_w, hr_h = hr_img.size
    lr_w = hr_w // scale
    lr_h = hr_h // scale

    if mode == "clean":
        return hr_img.resize((lr_w, lr_h), Image.Resampling.BICUBIC)

    if mode == "jpeg75":
        lr = hr_img.resize((lr_w, lr_h), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        lr.save(buf, format="JPEG", quality=75, subsampling=2 if not luma_only else 0)
        buf.seek(0)
        out = Image.open(buf)
        return out.convert("L") if luma_only else out.convert("RGB")

    if mode == "real_blind":
        # Deterministic realistic ugly web-rip (2nd-order blur + intermediate scale + double JPEG)
        work = hr_img.filter(ImageFilter.GaussianBlur(radius=0.85))
        mid_w = max(lr_w + 4, int(round(lr_w * 1.15)))
        mid_h = max(lr_h + 4, int(round(lr_h * 1.15)))
        work = work.resize((mid_w, mid_h), Image.Resampling.BILINEAR)
        buf1 = io.BytesIO()
        work.save(buf1, format="JPEG", quality=62, subsampling=0 if luma_only else 2)
        buf1.seek(0)
        work = Image.open(buf1)
        work = work.convert("L") if luma_only else work.convert("RGB")
        work = work.resize((lr_w, lr_h), Image.Resampling.BICUBIC)
        buf2 = io.BytesIO()
        work.save(buf2, format="JPEG", quality=68, subsampling=0 if luma_only else 2)
        buf2.seek(0)
        out = Image.open(buf2)
        return out.convert("L") if luma_only else out.convert("RGB")

    # Realistic training degradation ("realesrgan" / "mixed")
    p = rng.random()
    work = hr_img

    if p < 0.20:
        # 20% clean digital downscale (keeps clean artwork crisp without over-smoothing)
        kernel = rng.choices(RESIZE_KERNELS, weights=[0.45, 0.30, 0.15, 0.10], k=1)[0]
        return work.resize((lr_w, lr_h), kernel)

    if p < 0.65:
        # 45% 1st-order web compression (E-Hentai / Pixiv / digital manga scan)
        r_blur = rng.random()
        if r_blur < 0.45:
            sigma = rng.uniform(0.25, 1.15)
            work = work.filter(ImageFilter.GaussianBlur(radius=sigma))
        elif r_blur < 0.60:
            work = _apply_sinc_ringing(work, rng)
        kernel = rng.choices(RESIZE_KERNELS, weights=[0.35, 0.25, 0.25, 0.15], k=1)[0]
        lr = work.resize((lr_w, lr_h), kernel)
        if rng.random() < 0.25:
            lr = _add_noise(lr, rng.uniform(0.8, 3.0), rng, luma_only)
        fmt = "JPEG" if (rng.random() < 0.72 or luma_only) else "WEBP"
        q = rng.randint(48, 94) if fmt == "JPEG" else rng.randint(52, 94)
        return _compress_img(lr, fmt, q, luma_only, rng)

    # 35% True Real-ESRGAN 2nd-order blind degradation
    # Stage 1: blur/sinc -> intermediate random scale -> optional noise -> JPEG/WebP
    r1 = rng.random()
    if r1 < 0.65:
        work = work.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 1.65)))
    elif r1 < 0.85:
        work = _apply_sinc_ringing(work, rng)

    mid_scale = rng.uniform(0.65, 1.45)
    mid_w = max(16, int(round(lr_w * mid_scale)))
    mid_h = max(16, int(round(lr_h * mid_scale)))
    work = work.resize((mid_w, mid_h), rng.choice(RESIZE_KERNELS))

    if rng.random() < 0.40:
        work = _add_noise(work, rng.uniform(1.0, 4.5), rng, luma_only)

    fmt1 = "JPEG" if (rng.random() < 0.78 or luma_only) else "WEBP"
    q1 = rng.randint(42, 86) if fmt1 == "JPEG" else rng.randint(48, 88)
    work = _compress_img(work, fmt1, q1, luma_only, rng)

    # Stage 2: 2nd blur/sinc -> final resize to exact lr_size -> final JPEG/WebP
    r2 = rng.random()
    if r2 < 0.45:
        work = work.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.20, 0.90)))
    elif r2 < 0.65:
        work = _apply_sinc_ringing(work, rng)

    lr = work.resize((lr_w, lr_h), rng.choice(RESIZE_KERNELS))
    if rng.random() < 0.25:
        lr = _add_noise(lr, rng.uniform(0.6, 2.5), rng, luma_only)

    fmt2 = "JPEG" if (rng.random() < 0.78 or luma_only) else "WEBP"
    q2 = rng.randint(36, 84) if fmt2 == "JPEG" else rng.randint(44, 88)
    lr = _compress_img(lr, fmt2, q2, luma_only, rng)

    # Occasional final sinc ringing on LR (mimics sharpened web thumbnails)
    if rng.random() < 0.15:
        lr = _apply_sinc_ringing(lr, rng)
    return lr


def random_augment_pair(hr: Image.Image, rng: random.Random) -> Image.Image:
    """Lossless D4 dihedral augmentation (random horizontal/vertical flips + 90-deg rotations)."""
    if rng.random() < 0.5:
        hr = hr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        hr = hr.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if rng.random() < 0.5:
        hr = hr.transpose(Image.Transpose.ROTATE_90)
    return hr
