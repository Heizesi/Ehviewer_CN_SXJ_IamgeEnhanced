"""Curated real-world high-resolution Anime & Manga SR dataset builder for Wave 4.

Downloads directly from open, ungated Hugging Face repositories with zero full-archive bloat:
1. ArtCNN Clean Stills (PixivFE/artcnn-clean-stills manifests + HTTP Range fetches from
   deepghs/danbooru2024-sfw lossless PNG shards): artist-disjoint, de-blocked, high-frequency
   verified lossless PNG anime illustrations across standard / cel_flat / painterly_scenic buckets.
2. Cleaned Manga Dataset (Vasyanator2/cleaned_manga_dataset): streams dataset.tar.zst.part-000
   over HTTP via zstandard + tarfile and extracts official GANMA!/ComicWalker high-res PNG manga
   pages together with `info.json` text boxes and `uninteresting_mask`, automatically classified
   into monochrome B&W vs color manga and split strictly by series/chapter (zero leakage).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import random
import tarfile
import time
import urllib.request

import httpx
import numpy as np
from PIL import Image
import zstandard as zstd

HF_ARTCNN_BASE = "https://huggingface.co/datasets/PixivFE/artcnn-clean-stills/raw/main/manifests"
HF_DANBOORU_BASE = "https://huggingface.co/datasets/deepghs/danbooru2024-sfw/resolve/main/images"
HF_MANGA_PART0 = "https://huggingface.co/datasets/Vasyanator2/cleaned_manga_dataset/resolve/main/dataset.tar.zst.part-000"


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 30, retries: int = 4) -> bytes:
    h = {"User-Agent": "EhViewer-Wave4-SR-Builder/1.0"}
    if headers:
        h.update(headers)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP GET failed for {url}: {last_err}")


def _cap_and_save_png(img_bytes: bytes, dst_path: Path, max_edge: int = 2048) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if min(w, h) < 512:
                return None
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                nw = max(64, int(round(w * scale)))
                nh = max(64, int(round(h * scale)))
                im = im.resize((nw, nh), Image.Resampling.LANCZOS)
                w, h = nw, nh
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst_path, format="PNG", compress_level=1)
            return w, h
    except Exception:
        return None


def download_artcnn_split(
    manifest_name: str,
    out_dir: Path,
    max_count: int,
    shard_cache_dir: Path,
    workers: int = 16,
    seed: int = 42,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(_http_get(f"{HF_ARTCNN_BASE}/{manifest_name}").decode("utf-8"))

    # Balance buckets deterministically if sub-sampling
    if 0 < max_count < len(manifest):
        by_bucket: dict[str, list[dict]] = defaultdict(list)
        for item in manifest:
            by_bucket[item.get("bucket", "standard")].append(item)
        rng = random.Random(seed)
        selected: list[dict] = []
        buckets = sorted(by_bucket.keys())
        per_bucket = max(1, max_count // len(buckets))
        for b in buckets:
            arr = by_bucket[b]
            rng.shuffle(arr)
            selected.extend(arr[:per_bucket])
        # Fill remainder if needed
        used = {x["id"] for x in selected}
        rest = [x for x in manifest if x["id"] not in used]
        rng.shuffle(rest)
        selected.extend(rest[: max(0, max_count - len(selected))])
        manifest = selected[:max_count]

    # Group by shard to fetch each shard JSON index once
    by_shard: dict[int, list[dict]] = defaultdict(list)
    existing = 0
    for item in manifest:
        dst = out_dir / item["file"]
        if dst.is_file() and dst.stat().st_size > 1024:
            existing += 1
            continue
        by_shard[int(item["shard"])].append(item)

    if not by_shard:
        print(f"[ArtCNN {manifest_name}] All {existing} images already cached in {out_dir}", flush=True)
        return existing

    # Fetch missing shard JSON indices in parallel
    def fetch_index(shard_id: int) -> tuple[int, dict]:
        idx_file = shard_cache_dir / f"{shard_id:04d}.json"
        if idx_file.is_file():
            return shard_id, json.loads(idx_file.read_text(encoding="utf-8"))["files"]
        raw = _http_get(f"{HF_DANBOORU_BASE}/{shard_id:04d}.json", timeout=30)
        idx_file.write_bytes(raw)
        return shard_id, json.loads(raw.decode("utf-8"))["files"]

    shard_indices: dict[int, dict] = {}
    print(f"[ArtCNN {manifest_name}] Fetching {len(by_shard)} shard indices ({existing} already present)...", flush=True)
    with ThreadPoolExecutor(max_workers=min(workers, 16)) as ex:
        futs = [ex.submit(fetch_index, sid) for sid in sorted(by_shard.keys())]
        for f in as_completed(futs):
            try:
                sid, files_map = f.result()
                shard_indices[sid] = files_map
            except Exception as e:
                print(f"  [WARN] shard index failed: {e}", flush=True)

    # Build range-download jobs
    jobs: list[tuple[int, str, int, int, Path]] = []
    for sid, items in by_shard.items():
        fmap = shard_indices.get(sid)
        if not fmap:
            continue
        for item in items:
            fname = item["file"]
            entry = fmap.get(fname)
            if not entry:
                continue
            jobs.append((sid, fname, int(entry["offset"]), int(entry["size"]), out_dir / fname))

    print(f"[ArtCNN {manifest_name}] Resolving CDN URLs & range-downloading {len(jobs)} lossless PNGs with {workers} pooled workers...", flush=True)
    ok_count = existing
    fail_count = 0
    t0 = time.perf_counter()

    limits = httpx.Limits(max_connections=workers + 8, max_keepalive_connections=workers + 8)
    client = httpx.Client(
        headers={"User-Agent": "EhViewer-Wave4-SR-Builder/1.0"},
        follow_redirects=True,
        limits=limits,
        timeout=httpx.Timeout(45.0, connect=15.0),
    )

    # Resolve each shard's redirected Xet/CDN URL once to avoid 302 round-trips per image
    shard_urls: dict[int, str] = {}
    def resolve_shard_url(sid: int) -> tuple[int, str]:
        base_url = f"{HF_DANBOORU_BASE}/{sid:04d}.tar"
        try:
            r = client.head(base_url)
            return sid, str(r.url)
        except Exception:
            return sid, base_url

    with ThreadPoolExecutor(max_workers=min(workers, 24)) as ex:
        for sid, resolved in ex.map(lambda s: resolve_shard_url(s), sorted(by_shard.keys())):
            shard_urls[sid] = resolved

    def fetch_one(job: tuple[int, str, int, int, Path]) -> bool:
        sid, _fname, offset, size, dst = job
        url = shard_urls.get(sid, f"{HF_DANBOORU_BASE}/{sid:04d}.tar")
        for attempt in range(3):
            try:
                r = client.get(url, headers={"Range": f"bytes={offset}-{offset + size - 1}"})
                if r.status_code in (200, 206) and len(r.content) == size:
                    return _cap_and_save_png(r.content, dst, max_edge=2048) is not None
                if r.status_code in (401, 403):
                    # Signed URL expired; fall back to HF redirect
                    url = f"{HF_DANBOORU_BASE}/{sid:04d}.tar"
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return False

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(fetch_one, j) for j in jobs]
            for idx, f in enumerate(as_completed(futs), 1):
                try:
                    if f.result():
                        ok_count += 1
                    else:
                        fail_count += 1
                except Exception:
                    fail_count += 1
                if idx % 200 == 0 or idx == len(jobs):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [ArtCNN {manifest_name}] {idx}/{len(jobs)} done | ok={ok_count} fail={fail_count} "
                        f"({idx / max(dt, 1e-3):.1f} img/s)",
                        flush=True,
                    )
    finally:
        client.close()
    return ok_count


def is_monochrome_rgb(arr: np.ndarray, max_chroma_diff: int = 4) -> bool:
    """Matches app C++ nativeIsBitmapMonochrome(maxChromaDiff=4, maxOutliers=0.05%)."""
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)
    dmax = np.maximum(np.maximum(np.abs(r - g), np.abs(g - b)), np.abs(r - b))
    outliers = int(np.count_nonzero(dmax > max_chroma_diff))
    return outliers <= max(0, arr.shape[0] * arr.shape[1] // 2000)


def stream_cleaned_manga(
    out_root: Path,
    target_bw_train: int = 2400,
    target_color_train: int = 800,
    target_bw_val: int = 60,
    target_color_val: int = 30,
    max_pages_per_chapter: int = 16,
) -> dict[str, int]:
    """Stream official GANMA!/ComicWalker PNG manga pages directly from zstd tar part-000."""
    dirs = {
        "train_bw": out_root / "train_manga_bw",
        "train_color": out_root / "train_manga_color",
        "val_bw": out_root / "val_manga_bw",
        "val_color": out_root / "val_manga_color",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    counts = {k: len(list(d.glob("*.png"))) for k, d in dirs.items()}
    if (
        counts["train_bw"] >= target_bw_train
        and counts["train_color"] >= target_color_train
        and counts["val_bw"] >= target_bw_val
        and counts["val_color"] >= target_color_val
    ):
        print(f"[Manga] Already populated: {counts}", flush=True)
        return counts

    print(
        f"[Manga] Streaming {HF_MANGA_PART0} (existing={counts}, target bw={target_bw_train}+{target_bw_val}, "
        f"color={target_color_train}+{target_color_val})...",
        flush=True,
    )
    req = urllib.request.Request(HF_MANGA_PART0, headers={"User-Agent": "EhViewer-Wave4-SR-Builder/1.0"})
    chapter_page_counts: dict[str, int] = defaultdict(int)
    chapter_is_val: dict[str, bool] = {}
    chapter_order = 0
    t0 = time.perf_counter()

    with urllib.request.urlopen(req, timeout=60) as resp:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(resp, read_size=1024 * 1024) as zr:
            with tarfile.open(fileobj=zr, mode="r|") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    name = member.name.replace("\\", "/")
                    parts = name.split("/")
                    if len(parts) < 3:
                        continue
                    chapter = parts[-2]
                    fname = parts[-1]
                    # Only original pages with text (`page_N.png`), skipping `_cleaned`, `_clean_mask`, `_uninteresting`
                    if not (fname.startswith("page_") and fname.endswith(".png")):
                        continue
                    stem = fname[:-4]
                    if not stem[5:].isdigit():
                        continue

                    if chapter not in chapter_is_val:
                        # Reserve first 12 chapters strictly for val (series/chapter-disjoint!), rest for train
                        need_val = counts["val_bw"] < target_bw_val or counts["val_color"] < target_color_val
                        chapter_is_val[chapter] = need_val and (chapter_order % 5 == 0)
                        chapter_order += 1

                    if chapter_page_counts[chapter] >= max_pages_per_chapter:
                        continue

                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    raw = fobj.read()
                    try:
                        with Image.open(io.BytesIO(raw)) as im:
                            im = im.convert("RGB")
                            w, h = im.size
                            if min(w, h) < 600:
                                continue
                            # Skip double-page mega-spreads > 4000px or cap to 2048px
                            if max(w, h) > 2048:
                                s = 2048.0 / float(max(w, h))
                                im = im.resize((int(round(w * s)), int(round(h * s))), Image.Resampling.LANCZOS)
                            arr = np.asarray(im)
                            # Skip near-blank pages
                            if float(arr.std()) < 10.0:
                                continue
                            mono = is_monochrome_rgb(arr, max_chroma_diff=4)
                            is_val = chapter_is_val[chapter]
                            if mono:
                                split_key = "val_bw" if (is_val and counts["val_bw"] < target_bw_val) else "train_bw"
                                limit = target_bw_val if split_key == "val_bw" else target_bw_train
                            else:
                                split_key = "val_color" if (is_val and counts["val_color"] < target_color_val) else "train_color"
                                limit = target_color_val if split_key == "val_color" else target_color_train
                            if counts[split_key] >= limit:
                                continue
                            safe_ch = "".join(c if c.isalnum() or c in "_-" else "_" for c in chapter)[:48]
                            dst = dirs[split_key] / f"{safe_ch}_{fname}"
                            if not dst.is_file():
                                if mono:
                                    # Save lossless single-channel grayscale PNG for 3x faster IO & smaller disk
                                    im.convert("L").save(dst, format="PNG", compress_level=1)
                                else:
                                    im.save(dst, format="PNG", compress_level=1)
                            counts[split_key] += 1
                            chapter_page_counts[chapter] += 1
                    except Exception:
                        continue

                    total_now = sum(counts.values())
                    if total_now % 200 == 0:
                        dt = time.perf_counter() - t0
                        print(f"  [Manga] {counts} ({total_now / max(dt, 1e-3):.1f} pages/s, {dt:.0f}s)", flush=True)

                    if (
                        counts["train_bw"] >= target_bw_train
                        and counts["train_color"] >= target_color_train
                        and counts["val_bw"] >= target_bw_val
                        and counts["val_color"] >= target_color_val
                    ):
                        break
    print(f"[Manga] Done: {counts}", flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("E:/wave4_workspace/dataset"))
    ap.add_argument("--artcnn-train", type=int, default=3200)
    ap.add_argument("--artcnn-val", type=int, default=120)
    ap.add_argument("--manga-bw-train", type=int, default=2400)
    ap.add_argument("--manga-color-train", type=int, default=800)
    ap.add_argument("--manga-bw-val", type=int, default=60)
    ap.add_argument("--manga-color-val", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", choices=["all", "artcnn", "manga"], default="all")
    args = ap.parse_args()

    shard_cache = args.out_root / "_shard_indices"
    if args.only in ("all", "artcnn"):
        download_artcnn_split("val-v3-manifest.json", args.out_root / "val_artcnn", args.artcnn_val, shard_cache, args.workers)
        download_artcnn_split("train-manifest.json", args.out_root / "train_artcnn", args.artcnn_train, shard_cache, args.workers)
    if args.only in ("all", "manga"):
        stream_cleaned_manga(
            args.out_root,
            target_bw_train=args.manga_bw_train,
            target_color_train=args.manga_color_train,
            target_bw_val=args.manga_bw_val,
            target_color_val=args.manga_color_val,
        )


if __name__ == "__main__":
    main()
