"""Download upstream PyTorch SR weights, export to static ONNX, and update manifest.json."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

from export_sr_2x import ExportReport, compute_sha256, export_pth_to_onnx
from qat_w8a8_sr import export_pth_to_w8a8_qat_onnx
from quantize_sr_qdq import export_pth_to_qdq_onnx
ANIMEJANAI_ZIP_URL = (
    "https://github.com/the-database/mpv-upscale-2x_animejanai/releases/download/"
    "3.0.0/2x_AnimeJaNai_HD_V3_ModelsOnly.zip"
)
ANIMEJANAI_ZIP_SHA256 = "50eefb2b657a19934f33ca002ab8f701b5c960566bd54b23f658bdeb19d7788f"

REALCUGAN_BASE_URL = (
    "https://huggingface.co/spaces/ASesYusuf1/r44alc6g4n/resolve/"
    "a6d817d217ae0e14c8caf6d4eae764f32ca434d0/weights_v3"
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    onnx_filename: str
    family_id: str
    family_name: str
    family_name_zh: str
    recommended_for: str
    display_name: str
    display_name_zh: str
    description: str
    description_zh: str
    url: str
    cache_filename: str
    archive_member: str | None
    source_sha256: str
    target_scale: int
    tile_size: int
    overlap: int
    license_name: str
    author: str
    homepage: str
    is_default: bool = False
    quantize_qdq: bool = False
    qat_w8a8: bool = False
    qat_steps: int = 400
    collapse_srvgg: bool = False
    rrdb_diag_cle: bool = False
    zero_barrier_rrdb: bool = False
    nhwc_io: bool = True
    calib_samples: int = 24
BUILTIN_SPECS: tuple[ModelSpec, ...] = (
    # --- 1. Real-ESRGAN AnimeVideo v3 (2x / 3x / 4x) ---
    ModelSpec(
        model_id="animevideo_v3_x2",
        onnx_filename="realesr_animevideov3_x2_256.onnx",
        family_id="animevideo_v3",
        family_name="AnimeVideo v3",
        family_name_zh="AnimeVideo v3（均衡高清）",
        recommended_for="both",
        display_name="AnimeVideo v3 (2x Balanced)",
        display_name_zh="AnimeVideo v3 (2× 均衡)",
        description="Compact anime SR network balanced for crisp manga line art and animations (2x).",
        description_zh="基于 realesr-animevideov3 导出 2× 模型，推理快、常规线条与对话稳健。",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        cache_filename="realesr-animevideov3.pth",
        archive_member=None,
        source_sha256="b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        target_scale=2,
        tile_size=256,
        overlap=16,
        license_name="BSD-3-Clause",
        author="Xintao Wang (xinntao/Real-ESRGAN)",
        homepage="https://github.com/xinntao/Real-ESRGAN",
        is_default=True,
        quantize_qdq=True,
        collapse_srvgg=True,
    ),
    ModelSpec(
        model_id="realesr_animevideov3_x3",
        onnx_filename="realesr_animevideov3_x3.onnx",
        family_id="animevideo_v3",
        family_name="AnimeVideo v3",
        family_name_zh="AnimeVideo v3（均衡高清）",
        recommended_for="both",
        display_name="AnimeVideo v3 (3x)",
        display_name_zh="AnimeVideo v3 (3×)",
        description="Compact anime SR network resampled cleanly to 3x via bilinear filter.",
        description_zh="基于 realesr-animevideov3 导出的 3× 清晰度增强模型，适合中等分辨率漫图。",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        cache_filename="realesr-animevideov3.pth",
        archive_member=None,
        source_sha256="b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        target_scale=3,
        tile_size=192,
        overlap=12,
        license_name="BSD-3-Clause",
        author="Xintao Wang (xinntao/Real-ESRGAN)",
        homepage="https://github.com/xinntao/Real-ESRGAN",
        quantize_qdq=True,
        collapse_srvgg=True,
    ),
    ModelSpec(
        model_id="realesr_animevideov3_x4",
        onnx_filename="realesr_animevideov3_x4.onnx",
        family_id="animevideo_v3",
        family_name="AnimeVideo v3",
        family_name_zh="AnimeVideo v3（均衡高清）",
        recommended_for="both",
        display_name="AnimeVideo v3 (4x Native)",
        display_name_zh="AnimeVideo v3 (4× 原生)",
        description="Native 4x Real-ESRGAN AnimeVideo v3 compact network for small illustrations.",
        description_zh="原生 4× AnimeVideo v3 模型，适用于早期低分辨率漫图与小尺寸动图。",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        cache_filename="realesr-animevideov3.pth",
        archive_member=None,
        source_sha256="b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        target_scale=4,
        tile_size=192,
        overlap=16,
        license_name="BSD-3-Clause",
        author="Xintao Wang (xinntao/Real-ESRGAN)",
        homepage="https://github.com/xinntao/Real-ESRGAN",
        quantize_qdq=True,
        collapse_srvgg=True,
    ),
    # --- 2. Real-CUGAN Conservative (2x / 3x / 4x) ---
    ModelSpec(
        model_id="realcugan_conservative_x2",
        onnx_filename="realcugan_conservative_x2.onnx",
        family_id="realcugan_conservative",
        family_name="Real-CUGAN Conservative",
        family_name_zh="Real-CUGAN 保守版（线条最干净）",
        recommended_for="static",
        display_name="Real-CUGAN Conservative (2x)",
        display_name_zh="Real-CUGAN 保守版 (2×)",
        description="Conservative UpCunet 2x weights tailored to keep fine text and clean line art free of ringing.",
        description_zh="Real-CUGAN UpCunet 2× 保守版，极佳文字笔画还原且不易产生振铃。",
        url=f"{REALCUGAN_BASE_URL}/up2x-latest-conservative.pth",
        cache_filename="up2x-latest-conservative.pth",
        archive_member=None,
        source_sha256="6cfe3b23687915d08ba96010f25198d9cfe8a683aa4131f1acf7eaa58ee1de93",
        target_scale=2,
        tile_size=256,
        overlap=16,
        license_name="MIT",
        author="bilibili / ailab",
        homepage="https://github.com/bilibili/ailab/tree/main/Real-CUGAN",
    ),
    ModelSpec(
        model_id="realcugan_conservative_x3",
        onnx_filename="realcugan_conservative_x3.onnx",
        family_id="realcugan_conservative",
        family_name="Real-CUGAN Conservative",
        family_name_zh="Real-CUGAN 保守版（线条最干净）",
        recommended_for="static",
        display_name="Real-CUGAN Conservative (3x)",
        display_name_zh="Real-CUGAN 保守版 (3×)",
        description="Native 3x Real-CUGAN Conservative UpCunet model for crisp manga and CG.",
        description_zh="原生 3× Real-CUGAN 保守版，兼顾干净线条、网点与对白细节。",
        url=f"{REALCUGAN_BASE_URL}/up3x-latest-conservative.pth",
        cache_filename="up3x-latest-conservative.pth",
        archive_member=None,
        source_sha256="f6ea5fd20380413beb2701182483fd80c2e86f3b3f08053eb3df4975184aefe3",
        target_scale=3,
        tile_size=192,
        overlap=12,
        license_name="MIT",
        author="bilibili / ailab",
        homepage="https://github.com/bilibili/ailab/tree/main/Real-CUGAN",
    ),
    ModelSpec(
        model_id="realcugan_conservative_x4",
        onnx_filename="realcugan_conservative_x4.onnx",
        family_id="realcugan_conservative",
        family_name="Real-CUGAN Conservative",
        family_name_zh="Real-CUGAN 保守版（线条最干净）",
        recommended_for="static",
        display_name="Real-CUGAN Conservative (4x)",
        display_name_zh="Real-CUGAN 保守版 (4×)",
        description="Native 4x Real-CUGAN Conservative UpCunet model for low-res comics and illustrations.",
        description_zh="原生 4× Real-CUGAN 保守版，为低清漫画/CG提供柔和自然的超高倍率放大。",
        url=f"{REALCUGAN_BASE_URL}/up4x-latest-conservative.pth",
        cache_filename="up4x-latest-conservative.pth",
        archive_member=None,
        source_sha256="a8c8185def699b0883662a02df0ef2e6db3b0275170b6cc0d28089b64b273427",
        target_scale=4,
        tile_size=192,
        overlap=16,
        license_name="MIT",
        author="bilibili / ailab",
        homepage="https://github.com/bilibili/ailab/tree/main/Real-CUGAN",
    ),
    # --- 3. APISR RRDB (2x / 4x native; 3x via C++ resample of 4x) ---
    ModelSpec(
        model_id="apisr_rrdb_x2",
        onnx_filename="apisr_rrdb_x2.onnx",
        family_id="apisr_rrdb",
        family_name="APISR RRDB",
        family_name_zh="APISR RRDB（手绘细节锐利）",
        recommended_for="static",
        display_name="APISR RRDB Anime (2x)",
        display_name_zh="APISR RRDB (2×)",
        description="6-block RRDB anime generator restoring compressed thin hand-drawn lines (2x).",
        description_zh="2024 CVPR APISR 2× 模型，针对压缩伪影、模糊线稿与手绘质感重建效果出色。",
        url="https://github.com/Kiteretsu77/APISR/releases/download/v0.1.0/2x_APISR_RRDB_GAN_generator.pth",
        cache_filename="2x_APISR_RRDB_GAN_generator.pth",
        archive_member=None,
        source_sha256="3b0d2b3a3c0461ac17d00f4f32240666fb832b738ea5a48449b1acf07fbb07e5",
        target_scale=2,
        tile_size=256,
        overlap=16,
        license_name="MIT",
        author="Boyang Wang et al. (Kiteretsu77)",
        homepage="https://github.com/Kiteretsu77/APISR",
        quantize_qdq=True,
        zero_barrier_rrdb=True,
        calib_samples=12,
    ),
    ModelSpec(
        model_id="apisr_rrdb_x4",
        onnx_filename="apisr_rrdb_x4.onnx",
        family_id="apisr_rrdb",
        family_name="APISR RRDB",
        family_name_zh="APISR RRDB（手绘细节锐利）",
        recommended_for="static",
        display_name="APISR RRDB Anime (4x)",
        display_name_zh="APISR RRDB (4×)",
        description="Native 4x 6-block RRDB anime generator (also powers 3x via native output resample).",
        description_zh="原生 4× APISR 6-RRDB 网络（亦可在端侧自动重采样服务 3× 档位）。",
        url="https://github.com/Kiteretsu77/APISR/releases/download/v0.2.0/4x_APISR_RRDB_GAN_generator.pth",
        cache_filename="4x_APISR_RRDB_GAN_generator.pth",
        archive_member=None,
        source_sha256="6bd14a66224c90d4754011f378ac828b18e221f2d031026ec99cb5facdf40c19",
        target_scale=4,
        tile_size=160,
        overlap=16,
        license_name="MIT",
        author="Boyang Wang et al. (Kiteretsu77)",
        homepage="https://github.com/Kiteretsu77/APISR",
        quantize_qdq=True,
        zero_barrier_rrdb=True,
        calib_samples=12,
    ),
    # --- 4. Real-ESRGAN x4plus Anime 6B (4x native; 2x/3x via C++ resample) ---
    ModelSpec(
        model_id="realesrgan_anime_6b_x4",
        onnx_filename="realesrgan_anime_6b_x4.onnx",
        family_id="realesrgan_anime_6b",
        family_name="Real-ESRGAN Anime 6B",
        family_name_zh="Anime 6B（极清细节）",
        recommended_for="static",
        display_name="Real-ESRGAN x4plus Anime 6B (4x)",
        display_name_zh="Real-ESRGAN Anime 6B (4×)",
        description="High-fidelity 6-block RRDB anime/illustration network (also supports 2x/3x resample).",
        description_zh="经典高画质 6-RRDB 插画精修模型，支持端侧原生重采样至 2×/3×/4×。",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        cache_filename="RealESRGAN_x4plus_anime_6B.pth",
        archive_member=None,
        source_sha256="f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da",
        target_scale=4,
        tile_size=160,
        overlap=16,
        license_name="BSD-3-Clause",
        author="Xintao Wang (xinntao/Real-ESRGAN)",
        homepage="https://github.com/xinntao/Real-ESRGAN",
        quantize_qdq=True,
        zero_barrier_rrdb=True,
        rrdb_diag_cle=True,
        calib_samples=12,
    ),
    # --- 5. AnimeJaNai V3 Compact (2x native; 3x/4x via 2-pass 2x cascade) ---
    ModelSpec(
        model_id="animejanai_compact_x2",
        onnx_filename="animejanai_compact_x2_256.onnx",
        family_id="animejanai_compact",
        family_name="AnimeJaNai Compact",
        family_name_zh="AnimeJaNai Compact（动漫纹理）",
        recommended_for="both",
        display_name="AnimeJaNai HD V3 Compact (2x)",
        display_name_zh="AnimeJaNai Compact (2× 纹理保真)",
        description="Native 2x AnimeJaNai HD V3 Compact model; conservative on fine strokes and screentones.",
        description_zh="原生 2× AnimeJaNai HD V3 Compact，对细小文字笔画与动漫纹理保真极佳。",
        url=ANIMEJANAI_ZIP_URL,
        cache_filename="2x_AnimeJaNai_HD_V3_ModelsOnly.zip",
        archive_member="2x_AnimeJaNai_HD_V3_ModelsOnly/2x_AnimeJaNai_HD_V3_Compact.pth",
        source_sha256="af7307eee19e5982a8014dd0e4650d3bde2e25aa78d2105a4bdfd947636e4c8f",
        target_scale=2,
        tile_size=256,
        overlap=16,
        license_name="CC-BY-NC-SA-4.0",
        author="the-database (mpv-AnimeJaNai)",
        homepage="https://github.com/the-database/mpv-upscale-2x_animejanai",
        quantize_qdq=True,
        qat_w8a8=True,
        qat_steps=400,
        collapse_srvgg=True,
    ),
    # --- 6. AnimeJaNai V3 UltraCompact (2x native; recommended animated default) ---
    ModelSpec(
        model_id="animejanai_hd_v3_ultracompact_x2",
        onnx_filename="animejanai_hd_v3_ultracompact_x2.onnx",
        family_id="animejanai_ultracompact",
        family_name="AnimeJaNai UltraCompact",
        family_name_zh="AnimeJaNai Ultra（动图高速）",
        recommended_for="animated",
        display_name="AnimeJaNai HD V3 UltraCompact (2x)",
        display_name_zh="AnimeJaNai Ultra (2× 动图高速)",
        description="Ultra-fast lightweight SRVGGNetCompact ideal for multi-frame GIF/WebP animations.",
        description_zh="轻量高速版本（~1.2 MB），专为多帧 GIF / WebP 动图流畅推理优化。",
        url=ANIMEJANAI_ZIP_URL,
        cache_filename="2x_AnimeJaNai_HD_V3_ModelsOnly.zip",
        archive_member="2x_AnimeJaNai_HD_V3_ModelsOnly/2x_AnimeJaNai_HD_V3_UltraCompact.pth",
        source_sha256="7c74ae2f919a31b96a08afc7dee37f1d1bae8b80844b7cc24ee82d43efd64110",
        target_scale=2,
        tile_size=256,
        overlap=16,
        license_name="CC-BY-NC-SA-4.0",
        author="the-database (mpv-AnimeJaNai)",
        homepage="https://github.com/the-database/mpv-upscale-2x_animejanai",
        quantize_qdq=True,
        qat_w8a8=True,
        qat_steps=450,
        collapse_srvgg=True,
    ),
    # --- 7. AnimeJaNai V3 SuperUltraCompact (2x native; ultra-lightweight) ---
    ModelSpec(
        model_id="animejanai_hd_v3_suc_x2",
        onnx_filename="animejanai_hd_v3_suc_x2.onnx",
        family_id="animejanai_suc",
        family_name="AnimeJaNai SuperUltra",
        family_name_zh="AnimeJaNai SUC（极速轻量）",
        recommended_for="animated",
        display_name="AnimeJaNai HD V3 SuperUltraCompact (2x)",
        display_name_zh="AnimeJaNai SUC (2× 极速轻量)",
        description="Minimal-latency (~0.2 MB) SRVGGNetCompact optimized for dense animation bursts.",
        description_zh="极致轻量版（~0.2 MB），适合百帧级动图低功耗极速批量处理。",
        url=ANIMEJANAI_ZIP_URL,
        cache_filename="2x_AnimeJaNai_HD_V3_ModelsOnly.zip",
        archive_member="2x_AnimeJaNai_HD_V3_ModelsOnly/2x_AnimeJaNai_HD_V3_SuperUltraCompact.pth",
        source_sha256="402f81e5b3202dfead0e6d2e092c9fc0372b687bff4bf2b5da68735bdc8206c8",
        target_scale=2,
        tile_size=256,
        overlap=16,
        license_name="CC-BY-NC-SA-4.0",
        author="the-database (mpv-AnimeJaNai)",
        homepage="https://github.com/the-database/mpv-upscale-2x_animejanai",
        quantize_qdq=True,
        qat_w8a8=True,
        qat_steps=300,
        collapse_srvgg=True,
    ),
)


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    print(f"Downloading {url} -> {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "EhViewer-ModelPrep/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dest.write_bytes(data)


def verify_sha256(file_path: Path, expected_sha256: str) -> None:
    actual = compute_sha256(file_path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {file_path.name}: expected {expected_sha256}, got {actual}"
        )


def extract_pth_by_sha256(zip_path: Path, archive_member: str, expected_sha256: str, dest_dir: Path) -> Path:
    dest_path = dest_dir / Path(archive_member).name
    if dest_path.is_file() and compute_sha256(dest_path) == expected_sha256:
        return dest_path

    with zipfile.ZipFile(zip_path, "r") as zf:
        if archive_member not in zf.namelist():
            raise KeyError(f"Missing archive member '{archive_member}' in {zip_path.name}")
        raw = zf.read(archive_member)
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                f"Zip member {archive_member} SHA-256 mismatch: expected {expected_sha256}, got {actual}"
            )
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(raw)
        return dest_path


def build_manifest_entry(spec: ModelSpec, report: ExportReport) -> dict[str, object]:
    return {
        "id": spec.model_id,
        "familyId": spec.family_id,
        "familyName": spec.family_name,
        "familyNameZh": spec.family_name_zh,
        "recommendedFor": spec.recommended_for,
        "displayName": spec.display_name,
        "displayNameZh": spec.display_name_zh,
        "description": spec.description,
        "descriptionZh": spec.description_zh,
        "assetPath": f"enhance_models/{spec.onnx_filename}",
        "architecture": report.architecture,
        "dtype": report.tensor_dtype,
        "scale": report.effective_scale,
        "tileSize": spec.tile_size,
        "overlap": spec.overlap,
        "sizeBytes": report.size_bytes,
        "sha256": report.sha256,
        "opsetVersion": report.opset_version,
        "irVersion": report.ir_version,
        "author": spec.author,
        "license": spec.license_name,
        "sourceUrl": spec.url,
        "isDefault": spec.is_default,
    }


def write_notices(notices_path: Path, entries: list[tuple[ModelSpec, ExportReport]]) -> None:
    lines = [
        "# Third-Party Notices for Built-in Super-Resolution Models",
        "",
        "All `.onnx` models under `app/src/main/assets/enhance_models/` are converted directly",
        "from upstream public PyTorch checkpoints into standard static-shape ONNX models",
        "(`W8A16` QDQ with QNN-native `NHWC UINT8` I/O for `SRVGGNetCompact` and `RRDBNet`, and",
        "native `NHWC FP16` for multi-branch `UpCunet`; zero chip-bound precompiled binaries).",
    ]
    seen_families: set[str] = set()
    for spec, _ in entries:
        if spec.family_id not in seen_families:
            seen_families.add(spec.family_id)
            lines.append(f"## {spec.family_name} ({spec.license_name})")
            lines.append("")
            lines.append(f"- Author / Upstream: {spec.author}")
            lines.append(f"- Homepage: {spec.homepage}")
            lines.append(f"- Source URL: `{spec.url}`")
            lines.append("")

    lines.append("## Model Artifact Inventory")
    lines.append("")
    for spec, report in entries:
        lines.append(
            f"- `{spec.onnx_filename}` (`{spec.model_id}`): scale={report.effective_scale}x, tile={spec.tile_size}, "
            f"overlap={spec.overlap}, size={report.size_bytes} bytes, sha256=`{report.sha256}`"
        )
    lines.append("")
    notices_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    cache_dir = script_dir / ".cache_weights"
    assets_dir = repo_root / "app" / "src" / "main" / "assets" / "enhance_models"
    manifest_path = assets_dir / "manifest.json"
    notices_path = assets_dir / "THIRD_PARTY_NOTICES.md"

    manifest_models: list[dict[str, object]] = []
    reports: list[tuple[ModelSpec, ExportReport]] = []

    preserved_non_sr_assets = {"rife_v4_25_lite_384.onnx"}
    expected_onnx_names = {spec.onnx_filename for spec in BUILTIN_SPECS} | preserved_non_sr_assets
    if assets_dir.is_dir():
        for existing in assets_dir.glob("*.onnx"):
            if existing.name not in expected_onnx_names:
                existing.unlink()
                print(f"Removed obsolete duplicate asset: {existing.name}")
    for spec in BUILTIN_SPECS:
        cached = cache_dir / spec.cache_filename
        download_file(spec.url, cached)
        if spec.archive_member is not None:
            verify_sha256(cached, ANIMEJANAI_ZIP_SHA256)
            pth_path = extract_pth_by_sha256(cached, spec.archive_member, spec.source_sha256, cache_dir)
        else:
            verify_sha256(cached, spec.source_sha256)
            pth_path = cached

        onnx_out = assets_dir / spec.onnx_filename
        if spec.qat_w8a8:
            qdq_report = export_pth_to_w8a8_qat_onnx(
                pth_path=pth_path,
                output_path=onnx_out,
                tile_size=spec.tile_size,
                target_scale=spec.target_scale,
                collapse_srvgg=spec.collapse_srvgg,
                rrdb_diag_cle=spec.rrdb_diag_cle,
                qat_steps=spec.qat_steps,
                calib_samples=spec.calib_samples,
            )
            report = qdq_report.export_report
            print(
                f"[OK] {onnx_out.name} ({spec.model_id}): mode={qdq_report.quant_mode}, "
                f"scale={report.effective_scale}x, tile={spec.tile_size}, overlap={spec.overlap}, "
                f"size={report.size_bytes} B, meanPSNR={qdq_report.mean_psnr_db:.2f}dB, "
                f"minPSNR={qdq_report.min_psnr_db:.2f}dB, excl={qdq_report.excluded_nodes}",
                flush=True,
            )
        elif spec.quantize_qdq:
            qdq_report = export_pth_to_qdq_onnx(
                pth_path=pth_path,
                output_path=onnx_out,
                tile_size=spec.tile_size,
                target_scale=spec.target_scale,
                trunk_w8a8=False,
                calib_samples=spec.calib_samples,
                collapse_srvgg=spec.collapse_srvgg,
                rrdb_diag_cle=spec.rrdb_diag_cle,
                zero_barrier=spec.zero_barrier_rrdb,
                nhwc_uint8_io=spec.nhwc_io,
            )
            report = qdq_report.export_report
            print(
                f"[OK] {onnx_out.name} ({spec.model_id}): mode={qdq_report.quant_mode}, "
                f"scale={report.effective_scale}x, tile={spec.tile_size}, overlap={spec.overlap}, "
                f"size={report.size_bytes} B, meanPSNR={qdq_report.mean_psnr_db:.2f}dB, "
                f"minPSNR={qdq_report.min_psnr_db:.2f}dB, excl={qdq_report.excluded_nodes}",
                flush=True,
            )
        else:
            report = export_pth_to_onnx(
                pth_path=pth_path,
                output_path=onnx_out,
                tile_size=spec.tile_size,
                opset=17,
                max_diff_threshold=2.5e-2,
                target_scale=spec.target_scale,
                fp16=True,
                nhwc_io=spec.nhwc_io,
            )
            print(
                f"[OK] {onnx_out.name} ({spec.model_id}): mode={report.tensor_dtype}, "
                f"scale={report.effective_scale}x, tile={spec.tile_size}, overlap={spec.overlap}, "
                f"size={report.size_bytes} B, max_diff={report.max_abs_diff:.3e}",
                flush=True,
            )
        reports.append((spec, report))
        manifest_models.append(build_manifest_entry(spec, report))

    manifest = {
        "schemaVersion": 2,
        "defaultModelId": "animevideo_v3",
        "defaultAnimatedModelId": "animejanai_ultracompact",
        "models": manifest_models,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_notices(notices_path, reports)
    total_mb = sum(r.size_bytes for _, r in reports) / (1024.0 * 1024.0)
    print(f"Updated {manifest_path} with {len(manifest_models)} built-in models (total {total_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
