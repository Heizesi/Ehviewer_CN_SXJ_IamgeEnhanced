"""Download, verify, export, and register EhViewer's built-in 2x SR ONNX models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request
import zipfile

from export_sr_2x import ExportReport, compute_sha256, export_pth_to_onnx

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
CACHE_DIR = SCRIPT_DIR / ".cache_weights"
ASSETS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "enhance_models"

ANIMEVIDEO_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"
)
ANIMEVIDEO_PTH_SHA256 = "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d"

ANIMEJANAI_ZIP_URL = (
    "https://github.com/the-database/mpv-upscale-2x_animejanai/releases/download/"
    "3.0.0/2x_AnimeJaNai_HD_V3_ModelsOnly.zip"
)
ANIMEJANAI_COMPACT_PTH_SHA256 = "af7307eee19e5982a8014dd0e4650d3bde2e25aa78d2105a4bdfd947636e4c8f"


def download_file(url: str, dest: Path) -> Path:
    """Download URL to dest with atomic temp file if not already cached."""
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"Using cached file: {dest.name} ({dest.stat().st_size} bytes)")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    print(f"Downloading: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "EhViewer-SR-AssetTool/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 256)
    tmp_path.replace(dest)
    print(f"Downloaded : {dest.name} ({dest.stat().st_size} bytes)")
    return dest


def verify_sha256(path: Path, expected_sha256: str) -> None:
    """Raise ValueError if the file digest does not match expected_sha256."""
    actual = compute_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
        )


def extract_pth_by_sha256(zip_path: Path, expected_sha256: str, out_dir: Path) -> Path:
    """Find and extract the .pth entry matching expected_sha256 from zip_path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".pth"):
                continue
            data = zf.read(info)
            digest = hashlib.sha256(data).hexdigest()
            if digest.lower() == expected_sha256.lower():
                target_name = Path(info.filename).name
                target_path = out_dir / target_name
                target_path.write_bytes(data)
                print(f"Extracted matching checkpoint: {info.filename} -> {target_path.name}")
                return target_path
    raise FileNotFoundError(
        f"No .pth matching SHA-256 {expected_sha256} found inside {zip_path.name}"
    )


def build_manifest_entry(
    *,
    model_id: str,
    display_name: str,
    display_name_zh: str,
    description: str,
    description_zh: str,
    report: ExportReport,
    author: str,
    license_id: str,
    source_url: str,
    is_default: bool,
) -> dict[str, object]:
    """Build a manifest entry dict from an ExportReport and model metadata."""
    return {
        "id": model_id,
        "displayName": display_name,
        "displayNameZh": display_name_zh,
        "description": description,
        "descriptionZh": description_zh,
        "assetPath": f"enhance_models/{report.output_path.name}",
        "architecture": report.architecture,
        "scale": report.effective_scale,
        "tileSize": report.tile_size,
        "overlap": 16,
        "sizeBytes": report.size_bytes,
        "sha256": report.sha256,
        "opsetVersion": report.opset_version,
        "irVersion": report.ir_version,
        "author": author,
        "license": license_id,
        "sourceUrl": source_url,
        "isDefault": is_default,
    }


def main() -> int:
    animevideo_pth = download_file(ANIMEVIDEO_URL, CACHE_DIR / "realesr-animevideov3.pth")
    verify_sha256(animevideo_pth, ANIMEVIDEO_PTH_SHA256)

    animejanai_zip = download_file(
        ANIMEJANAI_ZIP_URL, CACHE_DIR / "2x_AnimeJaNai_HD_V3_ModelsOnly.zip"
    )
    animejanai_pth = extract_pth_by_sha256(
        animejanai_zip, ANIMEJANAI_COMPACT_PTH_SHA256, CACHE_DIR / "animejanai_hd_v3"
    )

    animevideo_out = ASSETS_DIR / "realesr_animevideov3_x2_256.onnx"
    animevideo_report = export_pth_to_onnx(
        pth_path=animevideo_pth,
        output_path=animevideo_out,
        tile_size=256,
        opset=17,
        max_diff_threshold=1e-4,
        allow_4x_downsample=True,
    )

    animejanai_out = ASSETS_DIR / "animejanai_compact_x2_256.onnx"
    animejanai_report = export_pth_to_onnx(
        pth_path=animejanai_pth,
        output_path=animejanai_out,
        tile_size=256,
        opset=17,
        max_diff_threshold=1e-4,
        allow_4x_downsample=False,
    )

    manifest = {
        "schemaVersion": 1,
        "models": [
            build_manifest_entry(
                model_id="animevideo_v3_x2",
                display_name="AnimeVideo v3 (Balanced Speed)",
                display_name_zh="AnimeVideo v3 (极速均衡)",
                description=(
                    "SRVGGNetCompact derived from realesr-animevideov3 with exact 2x2 average "
                    "downsampling; fast and stable for general manga lines and text."
                ),
                description_zh="基于 realesr-animevideov3 导出 2× 模型，推理快、常规线条与对话稳健。",
                report=animevideo_report,
                author="Xintao Wang (xinntao/Real-ESRGAN)",
                license_id="BSD-3-Clause",
                source_url="https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0",
                is_default=True,
            ),
            build_manifest_entry(
                model_id="animejanai_compact_x2",
                display_name="AnimeJaNai HD V3 Compact (Fine Text)",
                display_name_zh="AnimeJaNai Compact (文字/线条保真)",
                description=(
                    "Native 2x AnimeJaNai HD V3 Compact model; conservative on fine CJK strokes "
                    "and screentones."
                ),
                description_zh="原生 2× AnimeJaNai HD V3 Compact，对细小文字笔画与网点更保守。",
                report=animejanai_report,
                author="the-database (mpv-AnimeJaNai)",
                license_id="CC-BY-NC-SA-4.0",
                source_url="https://github.com/the-database/mpv-AnimeJaNai",
                is_default=False,
            ),
        ],
    }

    manifest_path = ASSETS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote manifest: {manifest_path}")

    for label, rep in [
        ("animevideo_v3_x2", animevideo_report),
        ("animejanai_compact_x2", animejanai_report),
    ]:
        print(
            f"\n[{label}] {rep.output_path.name}\n"
            f"  arch={rep.architecture}, scale={rep.native_scale}x->{rep.effective_scale}x, "
            f"ir={rep.ir_version}, opset={rep.opset_version}\n"
            f"  bytes={rep.size_bytes}, sha256={rep.sha256}\n"
            f"  max_diff={rep.max_abs_diff:.3e}, mean_diff={rep.mean_abs_diff:.3e}\n"
            f"  ops={rep.op_histogram}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
