"""Real-world Anime & Manga degradation and smart patch sampling for Wave 4 SR training.

Simulates the real distribution of EhViewer / Pixiv / E-Hentai / Tankobon manga images:
- 35% clean digital downscales (Bicubic / Lanczos / Area / Bilinear)
- 45% moderate web compression (random resize kernel + mild blur + real JPEG q55-95 or WebP q60-95)
- 20% heavier compressed scan / anime cap degradation (blur + JPEG q40-65 + slight noise)
"""

from __future__ import annotations

import io
import random
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter

RESIZE_KERNELS = (
    Image.Resampling.BICUBIC,
    Image.Resampling.LANCZOS,
    Image.Resampling.BILINEAR,
    Image.Resampling.BOX,
)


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
        # Fast edge energy + std score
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
    mode: str = "mixed",
) -> Image.Image:
    """Synthesize realistic LR image from clean lossless HR patch (`hr_size // scale`).

    `mode`:
      - "clean": clean bicubic downscale (standard SR benchmark evaluation)
      - "jpeg75": bicubic + JPEG q75 (realistic web compression evaluation)
      - "mixed": balanced 35% clean / 45% moderate JPEG-WebP / 20% heavy scan degradation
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

    # Mixed realistic training degradation
    p = rng.random()
    work = hr_img

    if p < 0.35:
        # Clean digital downscale with varied resize kernels (weighted towards bicubic/lanczos)
        kernel = rng.choices(RESIZE_KERNELS, weights=[0.45, 0.30, 0.15, 0.10], k=1)[0]
        return work.resize((lr_w, lr_h), kernel)

    if p < 0.80:
        # Moderate web compression (E-Hentai / Twitter / digital manga scan)
        if rng.random() < 0.35:
            sigma = rng.uniform(0.25, 0.85)
            work = work.filter(ImageFilter.GaussianBlur(radius=sigma))
        kernel = rng.choices(RESIZE_KERNELS, weights=[0.40, 0.25, 0.20, 0.15], k=1)[0]
        lr = work.resize((lr_w, lr_h), kernel)
        buf = io.BytesIO()
        if rng.random() < 0.72 or luma_only:
            q = rng.randint(58, 95)
            sub = 0 if luma_only else rng.choice([0, 2])
            lr.save(buf, format="JPEG", quality=q, subsampling=sub)
        else:
            q = rng.randint(62, 95)
            lr.save(buf, format="WEBP", quality=q, method=1)
        buf.seek(0)
        out = Image.open(buf)
        return out.convert("L") if luma_only else out.convert("RGB")

    # Heavy web/scan degradation (20%): stronger blur + q40-65 JPEG + mild sensor noise
    if rng.random() < 0.55:
        sigma = rng.uniform(0.5, 1.35)
        work = work.filter(ImageFilter.GaussianBlur(radius=sigma))
    kernel = rng.choice(RESIZE_KERNELS)
    lr = work.resize((lr_w, lr_h), kernel)

    if rng.random() < 0.45:
        arr = np.asarray(lr, dtype=np.float32)
        noise_std = rng.uniform(1.0, 4.0)
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, noise_std, size=arr.shape)
        arr = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        lr = Image.fromarray(arr, mode="L" if luma_only else "RGB")

    buf = io.BytesIO()
    q = rng.randint(42, 68)
    lr.save(buf, format="JPEG", quality=q, subsampling=0 if luma_only else 2)
    buf.seek(0)
    out = Image.open(buf)
    return out.convert("L") if luma_only else out.convert("RGB")


def random_augment_pair(hr: Image.Image, rng: random.Random) -> Image.Image:
    """Lossless D4 dihedral augmentation (random horizontal/vertical flips + 90-deg rotations)."""
    if rng.random() < 0.5:
        hr = hr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        hr = hr.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if rng.random() < 0.5:
        hr = hr.transpose(Image.Transpose.ROTATE_90)
    return hr
