"""Install trained Wave 4.5 Perceptual Anime-6B Distilled W8A8 ONNX models into app/src/main/assets/enhance_models/."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "enhance_models"
MANIFEST_PATH = ASSETS_DIR / "manifest.json"
DEFAULT_EXPORT_DIR = Path("E:/wave4_workspace/exported_onnx_v45")

WAVE4_MANIFEST_ENTRIES = [
    {
        "id": "ehsr_v4_rgb_x2",
        "familyId": "ehsr_v4",
        "familyName": "EhSR Turbo v4.5 (Anime-6B Distilled NPU)",
        "familyNameZh": "EhSR 极速 v4.5（Anime 6B 感知蒸馏 · 2×–4×）",
        "recommendedFor": "both",
        "displayName": "EhSR Turbo v4.5 (2x FullRes W8A8)",
        "displayNameZh": "EhSR 极速 v4.5（2× 全分辨率感知蒸馏）",
        "description": "Full-resolution Hexagon-v79 RepConv W8A8 model (Tile 256) perceptually distilled from Real-ESRGAN Anime 6B with 2nd-order blind degradation, VGG19 & UNet-SN GAN; auto-routes monochrome manga to 1-Ch Luma.",
        "descriptionZh": "全分辨率 Hexagon NPU W8A8 架构（Tile 256），以 Real-ESRGAN Anime 6B 为教师经二阶盲退化、VGG19 感知与 UNet-SN GAN 蒸馏；黑白漫自动切 1 通道专模。",
        "assetPath": "enhance_models/ehsr_v4_rgb_x2.onnx",
        "architecture": "EhSR-v4.5 FullRes-RepConv",
        "dtype": "qdq_w8a8_qat_nhwc_u8",
        "scale": 2,
        "tileSize": 256,
        "overlap": 16,
    },
    {
        "id": "ehsr_v4_rgb_x3",
        "familyId": "ehsr_v4",
        "familyName": "EhSR Turbo v4.5 (Anime-6B Distilled NPU)",
        "familyNameZh": "EhSR 极速 v4.5（Anime 6B 感知蒸馏 · 2×–4×）",
        "recommendedFor": "both",
        "displayName": "EhSR Turbo v4.5 (3x FullRes W8A8)",
        "displayNameZh": "EhSR 极速 v4.5（3× 全分辨率感知蒸馏）",
        "description": "Native 3x full-resolution Hexagon-v79 RepConv W8A8 model (Tile 192) perceptually distilled from Real-ESRGAN Anime 6B.",
        "descriptionZh": "原生 3× 全分辨率 Hexagon NPU 极速架构（Tile 192），经 Real-ESRGAN Anime 6B 感知与 GAN 蒸馏；黑白漫自动切 1 通道专模。",
        "assetPath": "enhance_models/ehsr_v4_rgb_x3.onnx",
        "architecture": "EhSR-v4.5 FullRes-RepConv",
        "dtype": "qdq_w8a8_qat_nhwc_u8",
        "scale": 3,
        "tileSize": 192,
        "overlap": 12,
    },
    {
        "id": "ehsr_v4_rgb_x4",
        "familyId": "ehsr_v4",
        "familyName": "EhSR Turbo v4.5 (Anime-6B Distilled NPU)",
        "familyNameZh": "EhSR 极速 v4.5（Anime 6B 感知蒸馏 · 2×–4×）",
        "recommendedFor": "both",
        "displayName": "EhSR Turbo v4.5 (4x FullRes W8A8)",
        "displayNameZh": "EhSR 极速 v4.5（4× 全分辨率感知蒸馏）",
        "description": "Native 4x full-resolution Hexagon-v79 RepConv W8A8 model (Tile 192) perceptually distilled from Real-ESRGAN Anime 6B with 2nd-order blind degradation.",
        "descriptionZh": "原生 4× 全分辨率 Hexagon NPU 极速架构（Tile 192），经 Real-ESRGAN Anime 6B 感知与 GAN 蒸馏；黑白漫自动切 1 通道专模。",
        "assetPath": "enhance_models/ehsr_v4_rgb_x4.onnx",
        "architecture": "EhSR-v4.5 FullRes-RepConv",
        "dtype": "qdq_w8a8_qat_nhwc_u8",
        "scale": 4,
        "tileSize": 192,
        "overlap": 16,
    },
    {
        "id": "ehsr_v4_luma_x2",
        "familyId": "ehsr_v4_luma",
        "familyName": "EhSR Turbo v4.5 Luma (Monochrome Companion)",
        "familyNameZh": "EhSR 极速 v4.5 灰度专模（内置伴生）",
        "recommendedFor": "internal_luma",
        "displayName": "EhSR Turbo v4.5 Luma (2x 1-Ch)",
        "displayNameZh": "EhSR 极速 v4.5 灰度专模（2× 单通道）",
        "description": "1-channel monochrome manga specialist paired automatically with EhSR Turbo v4.5 2x.",
        "descriptionZh": "EhSR 极速 v4.5 2× 自动伴生 1 通道黑白漫专模（1/3 ION DMA）。",
        "assetPath": "enhance_models/ehsr_v4_luma_x2.onnx",
        "architecture": "EhSR-v4.5 FullRes-RepConv Luma",
        "dtype": "qdq_w8a8_qat_nhwc_u8_luma",
        "scale": 2,
        "tileSize": 256,
        "overlap": 16,
    },
    {
        "id": "ehsr_v4_luma_x3",
        "familyId": "ehsr_v4_luma",
        "familyName": "EhSR Turbo v4.5 Luma (Monochrome Companion)",
        "familyNameZh": "EhSR 极速 v4.5 灰度专模（内置伴生）",
        "recommendedFor": "internal_luma",
        "displayName": "EhSR Turbo v4.5 Luma (3x 1-Ch)",
        "displayNameZh": "EhSR 极速 v4.5 灰度专模（3× 单通道）",
        "description": "1-channel monochrome manga specialist paired automatically with EhSR Turbo v4.5 3x.",
        "descriptionZh": "EhSR 极速 v4.5 3× 自动伴生 1 通道黑白漫专模。",
        "assetPath": "enhance_models/ehsr_v4_luma_x3.onnx",
        "architecture": "EhSR-v4.5 FullRes-RepConv Luma",
        "dtype": "qdq_w8a8_qat_nhwc_u8_luma",
        "scale": 3,
        "tileSize": 192,
        "overlap": 12,
    },
    {
        "id": "ehsr_v4_luma_x4",
        "familyId": "ehsr_v4_luma",
        "familyName": "EhSR Turbo v4.5 Luma (Monochrome Companion)",
        "familyNameZh": "EhSR 极速 v4.5 灰度专模（内置伴生）",
        "recommendedFor": "internal_luma",
        "displayName": "EhSR Turbo v4.5 Luma (4x 1-Ch)",
        "displayNameZh": "EhSR 极速 v4.5 灰度专模（4× 单通道）",
        "description": "1-channel monochrome manga specialist paired automatically with EhSR Turbo v4.5 4x.",
        "descriptionZh": "EhSR 极速 v4.5 4× 自动伴生 1 通道黑白漫专模。",
        "assetPath": "enhance_models/ehsr_v4_luma_x4.onnx",
        "architecture": "EhSR-v4.5 FullRes-RepConv Luma",
        "dtype": "qdq_w8a8_qat_nhwc_u8_luma",
        "scale": 4,
        "tileSize": 192,
        "overlap": 16,
    },
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def install(export_dir: Path = DEFAULT_EXPORT_DIR) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    existing = [m for m in manifest["models"] if not m["id"].startswith("ehsr_v4_")]

    added = []
    for tpl in WAVE4_MANIFEST_ENTRIES:
        src = export_dir / f"{tpl['id']}.onnx"
        if not src.is_file():
            raise FileNotFoundError(f"Missing trained Wave 4.5 ONNX: {src}")
        dst = ASSETS_DIR / f"{tpl['id']}.onnx"
        shutil.copy2(src, dst)
        entry = dict(tpl)
        entry["sizeBytes"] = dst.stat().st_size
        entry["sha256"] = sha256_file(dst)
        entry["opsetVersion"] = 21
        entry["irVersion"] = 9
        entry["author"] = "EhViewer Image Enhanced Contributors (Wave 4.5 Perceptual Distillation)"
        entry["license"] = "Apache-2.0"
        entry["sourceUrl"] = "https://github.com/Heizesi/Ehviewer_CN_SXJ_IamgeEnhanced"
        entry["isDefault"] = False
        added.append(entry)
        print(f"[Installed] {dst.name:28s} {entry['sizeBytes']/1024:6.1f} KB sha256={entry['sha256'][:12]}")

    manifest["models"] = existing + added
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {MANIFEST_PATH} -> {len(manifest['models'])} total models ({len(added)} Wave 4.5 models)")

    notices_path = ASSETS_DIR / "THIRD_PARTY_NOTICES.md"
    if notices_path.is_file():
        lines = notices_path.read_text(encoding="utf-8").splitlines()
        cleaned = [
            ln
            for ln in lines
            if not ln.startswith("- `ehsr_v4_")
            and not ln.startswith("## EhSR Turbo v4")
            and not ln.startswith("- Distilled with ")
        ]
        out_lines: list[str] = []
        inserted_sec = False
        for ln in cleaned:
            if ln.strip() == "## Model Artifact Inventory" and not inserted_sec:
                out_lines.extend([
                    "## EhSR Turbo v4.5 (Apache-2.0)",
                    "",
                    "- Distilled with Real-ESRGAN Anime 6B (BSD-3-Clause) + VGG19 perceptual & UNet-SN GAN losses under 2nd-order blind degradation on curated ArtCNN/Danbooru2024 & Cleaned Manga datasets.",
                    "",
                ])
                inserted_sec = True
            out_lines.append(ln)
        for e in added:
            fname = Path(e["assetPath"]).name
            out_lines.append(
                f"- `{fname}` (`{e['id']}`): scale={e['scale']}x, tile={e['tileSize']}, overlap={e['overlap']}, "
                f"size={e['sizeBytes']} bytes, sha256=`{e['sha256']}`"
            )
        notices_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"Updated {notices_path}")


if __name__ == "__main__":
    install()
