"""Master Wave 4.5 RTX 5070 Perceptual Anime-6B Distillation + W8A8 QAT Runner for all 6 models.

Recommended execution:
  1. Pilot 4x visual gate first:
     python tools/wave4_sr/run_train_all.py --only ehsr_v4_rgb_x4
  2. Visually audit `visual_compare_v45.py` side-by-side crops vs Anime 6B & AnimeVideo v3.
  3. Run remaining 5 models (`ehsr_v4_luma_x4`, `ehsr_v4_rgb_x3`, `ehsr_v4_luma_x3`, `ehsr_v4_rgb_x2`, `ehsr_v4_luma_x2`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qat_export_wave4 import run_gpu_w8a8_qat_and_export
from train_wave4 import train_model

DEFAULT_ORDER = [
    ("ehsr_v4_rgb_x4", 18_000, 12, 48),
    ("ehsr_v4_luma_x4", 16_000, 12, 48),
    ("ehsr_v4_rgb_x3", 18_000, 12, 56),
    ("ehsr_v4_luma_x3", 16_000, 12, 56),
    ("ehsr_v4_rgb_x2", 18_000, 12, 56),
    ("ehsr_v4_luma_x2", 16_000, 12, 56),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=Path("E:/wave4_workspace/dataset"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("E:/wave4_workspace/checkpoints_v45"))
    ap.add_argument("--onnx-dir", type=Path, default=Path("E:/wave4_workspace/exported_onnx_v45"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--steps-scale", type=float, default=1.0)
    ap.add_argument("--qat-steps", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.onnx_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.onnx_dir / "wave45_training_summary.json"
    summary: dict[str, dict] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    t_all = time.perf_counter()
    for spec_name, base_steps, bs, lr_patch in DEFAULT_ORDER:
        if args.only and spec_name not in args.only:
            continue
        steps = max(1000, int(round(base_steps * args.steps_scale)))
        print(f"\n======================================================================", flush=True)
        print(f"WAVE 4.5 PERCEPTUAL PIPELINE: {spec_name} | steps={steps} bs={bs} lr_patch={lr_patch}", flush=True)
        print(f"======================================================================", flush=True)
        t0 = time.perf_counter()
        ckpt = train_model(
            spec_name=spec_name,
            dataset_root=args.dataset_root,
            out_dir=args.ckpt_dir,
            total_steps=steps,
            batch_size=bs,
            lr_patch=lr_patch,
            lr=3.5e-4,
            teacher_weight=0.70,
            gan_start_frac=0.65,
            gan_weight=0.03,
            num_workers=args.workers,
            eval_every=2000,
        )
        out_onnx = args.onnx_dir / f"{spec_name}.onnx"
        export_info = run_gpu_w8a8_qat_and_export(
            spec_name=spec_name,
            ckpt_path=ckpt,
            dataset_root=args.dataset_root,
            out_onnx=out_onnx,
            qat_steps=args.qat_steps,
            batch_size=16,
            lr=8.0e-5,
        )
        export_info["train_elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
        export_info["steps"] = steps
        summary[spec_name] = export_info
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f">>> COMPLETED {spec_name} in {export_info['train_elapsed_min']:.1f}m", flush=True)

    print(f"\n=== WAVE 4.5 BATCH COMPLETE in {(time.perf_counter() - t_all)/60.0:.1f}m ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
