"""Bit-exact static Tile retargeting & seam-quality audit for Wave 4.5 EhSRFullRes W8A8 ONNX models.

Because Wave 4.5 `EhSRFullRes` graphs contain exclusively spatial-size-invariant operators
(`Transpose`, `DequantizeLinear`, `Conv`, `Add`, `Concat`, `DepthToSpace`, `QuantizeLinear`) with
scalar/per-channel QDQ parameters and zero `Reshape`/constant shape tensors, changing `[1, T, T, C]`
to `[1, T_new, T_new, C]` + running strict ONNX shape inference preserves 100% identical weights
and learned QAT scales/zero-points with 0 re-quantization drift.

This script also simulates the exact `TilePlan.kt` + `sr_tile.cpp` outer-border-aligned 2D linear
feathering against a single full-frame (un-tiled) pass to measure interior & seam-band PSNR/MAE
across candidate `(tileSize, overlapIn)` pairs before on-device SM8750 silicon benchmarking.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import shape_inference
import onnxruntime as ort
from PIL import Image

MAX_QNN_RANK = 4


def retarget_static_nhwc_onnx(src_onnx: Path, new_tile: int, out_onnx: Path | None = None) -> onnx.ModelProto:
    m = onnx.load(str(src_onnx))
    g = m.graph
    assert len(g.input) == 1 and len(g.output) == 1
    in_dims = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in g.output[0].type.tensor_type.shape.dim]
    assert len(in_dims) == 4 and len(out_dims) == 4
    old_tile = int(in_dims[1])
    ch = int(in_dims[3])
    scale = int(out_dims[1]) // old_tile
    assert out_dims == [1, old_tile * scale, old_tile * scale, ch]

    allowed_ops = {"Add", "Concat", "Conv", "DepthToSpace", "DequantizeLinear", "QuantizeLinear", "Relu", "Transpose"}
    actual_ops = {n.op_type for n in g.node}
    unsupported = actual_ops - allowed_ops
    assert not unsupported, f"Graph contains shape-bound ops {unsupported} in {src_onnx.name}"

    g.input[0].type.tensor_type.shape.dim[1].dim_value = int(new_tile)
    g.input[0].type.tensor_type.shape.dim[2].dim_value = int(new_tile)
    g.output[0].type.tensor_type.shape.dim[1].dim_value = int(new_tile * scale)
    g.output[0].type.tensor_type.shape.dim[2].dim_value = int(new_tile * scale)

    # Prune any orphaned initializers left over from I/O QDQ wrapping so ORT emits 0 warnings
    used_inputs = {inp for n in g.node for inp in n.input if inp}
    kept_inits = [init for init in g.initializer if init.name in used_inputs]
    if len(kept_inits) != len(g.initializer):
        del g.initializer[:]
        g.initializer.extend(kept_inits)

    del g.value_info[:]
    inferred = shape_inference.infer_shapes(m, check_type=True, strict_mode=True)
    if inferred.ir_version > 9:
        inferred.ir_version = 9
    onnx.checker.check_model(inferred)

    for vi in list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info):
        tt = vi.type.tensor_type
        if tt.HasField("shape"):
            assert len(tt.shape.dim) <= MAX_QNN_RANK, f"Rank > {MAX_QNN_RANK} on {vi.name}"

    if out_onnx is not None:
        out_onnx.parent.mkdir(parents=True, exist_ok=True)
        onnx.save_model(inferred, str(out_onnx), save_as_external_data=False)
    return inferred


def retarget_to_arbitrary_hw_bytes(src_onnx: Path, h: int, w: int) -> bytes:
    """Build an in-memory full-frame static `[1, H, W, C]` ONNX graph for seam-free ground truth."""
    m = onnx.load(str(src_onnx))
    g = m.graph
    in_dims = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in g.output[0].type.tensor_type.shape.dim]
    scale = int(out_dims[1]) // int(in_dims[1])
    g.input[0].type.tensor_type.shape.dim[1].dim_value = int(h)
    g.input[0].type.tensor_type.shape.dim[2].dim_value = int(w)
    g.output[0].type.tensor_type.shape.dim[1].dim_value = int(h * scale)
    g.output[0].type.tensor_type.shape.dim[2].dim_value = int(w * scale)
    del g.value_info[:]
    inferred = shape_inference.infer_shapes(m, check_type=True, strict_mode=True)
    return inferred.SerializeToString()


@dataclass
class AxisSlice:
    index: int
    src_start: int
    dst_start: int
    valid_start: int
    valid_len: int
    has_prev: bool
    keep_next: bool


def build_axis_slices(input_len: int, tile_size: int, overlap_in: int, scale: int) -> list[AxisSlice]:
    """Exact mirror of `TilePlan.kt::buildAxisSlices`."""
    tile_out = tile_size * scale
    out_len = input_len * scale
    if input_len <= tile_size:
        return [AxisSlice(0, 0, 0, 0, out_len, False, False)]
    eff_ov = max(4, min(overlap_in, max(4, tile_size // 4)))
    eff_ov -= eff_ov & 1
    ov_out = eff_ov * scale
    margin_out = ov_out // 2
    stride_in = tile_size - 2 * eff_ov
    stride_out = stride_in * scale
    slices: list[AxisSlice] = []
    k = 0
    while True:
        src_start = k * stride_in
        is_last = (k * stride_out + tile_out) >= out_len
        if k == 0:
            dst_start = 0
            valid_start = 0
            valid_len = out_len if is_last else (tile_out - margin_out)
        elif is_last:
            dst_start = k * stride_out + margin_out
            valid_start = margin_out
            valid_len = out_len - dst_start
        else:
            dst_start = k * stride_out + margin_out
            valid_start = margin_out
            valid_len = tile_out - 2 * margin_out
        slices.append(AxisSlice(k, src_start, dst_start, valid_start, valid_len, k > 0, not is_last))
        if is_last:
            break
        k += 1
    return slices


def extract_clamped_tile(img: np.ndarray, src_x: int, src_y: int, tile_size: int) -> np.ndarray:
    h, w, c = img.shape
    ys = np.clip(np.arange(src_y, src_y + tile_size), 0, h - 1)
    xs = np.clip(np.arange(src_x, src_x + tile_size), 0, w - 1)
    return img[np.ix_(ys, xs, np.arange(c))]


def run_tiled_exact_blend(
    sess: ort.InferenceSession,
    img_u8: np.ndarray,
    tile_size: int,
    overlap_in: int,
    scale: int,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Exact 2D Partition-of-Unity linear blending matching `TilePlan.kt` + `sr_tile.cpp`."""
    h, w, c = img_u8.shape
    out_h, out_w = h * scale, w * scale
    eff_ov = max(4, min(overlap_in, max(4, tile_size // 4)))
    eff_ov -= eff_ov & 1
    ov_out = eff_ov * scale

    xs = build_axis_slices(w, tile_size, eff_ov, scale)
    ys = build_axis_slices(h, tile_size, eff_ov, scale)

    acc = np.zeros((out_h, out_w, c), dtype=np.float32)
    wsum = np.zeros((out_h, out_w, 1), dtype=np.float32)
    seam_mask = np.zeros((out_h, out_w), dtype=bool)

    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    for ys_i in ys:
        wy = np.ones((ys_i.valid_len,), dtype=np.float32)
        if ov_out > 0:
            ramp = (np.arange(ov_out, dtype=np.float32) + 0.5) / float(ov_out)
            if ys_i.has_prev:
                wy[:ov_out] = np.minimum(wy[:ov_out], ramp)
            if ys_i.keep_next:
                wy[-ov_out:] = np.minimum(wy[-ov_out:], ramp[::-1])
        for xs_i in xs:
            wx = np.ones((xs_i.valid_len,), dtype=np.float32)
            if ov_out > 0:
                ramp = (np.arange(ov_out, dtype=np.float32) + 0.5) / float(ov_out)
                if xs_i.has_prev:
                    wx[:ov_out] = np.minimum(wx[:ov_out], ramp)
                if xs_i.keep_next:
                    wx[-ov_out:] = np.minimum(wx[-ov_out:], ramp[::-1])

            tile_in = extract_clamped_tile(img_u8, xs_i.src_start, ys_i.src_start, tile_size)
            tile_out = sess.run([out_name], {in_name: tile_in[None]})[0][0].astype(np.float32)
            sub = tile_out[
                ys_i.valid_start : ys_i.valid_start + ys_i.valid_len,
                xs_i.valid_start : xs_i.valid_start + xs_i.valid_len,
                :,
            ]
            w2d = (wy[:, None] * wx[None, :])[:, :, None]
            y0, y1 = ys_i.dst_start, ys_i.dst_start + ys_i.valid_len
            x0, x1 = xs_i.dst_start, xs_i.dst_start + xs_i.valid_len
            acc[y0:y1, x0:x1, :] += sub * w2d
            wsum[y0:y1, x0:x1, :] += w2d
            if ys_i.has_prev:
                seam_mask[y0 : y0 + ov_out, x0:x1] = True
            if xs_i.has_prev:
                seam_mask[y0:y1, x0 : x0 + ov_out] = True

    assert float(np.max(np.abs(wsum - 1.0))) < 1e-4, f"Partition-of-unity broken: {np.min(wsum)}..{np.max(wsum)}"
    blended = np.clip(np.round(acc), 0.0, 255.0).astype(np.uint8)
    return blended, len(xs) * len(ys), seam_mask


def psnr_u8(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float, int]:
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    if mask is not None and np.any(mask):
        diff = diff[mask]
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(diff))
    mx = int(np.max(diff))
    psnr = 99.99 if mse < 1e-10 else float(10.0 * np.log10((255.0 * 255.0) / mse))
    return psnr, mae, mx


def run_audit(assets_dir: Path, eval_dir: Path) -> None:
    cases = [
        ("ehsr_v4_rgb_x2.onnx", eval_dir / "col_1200x1700_blind.jpg", False, [(256, 16), (320, 10), (384, 16), (384, 10), (384, 8)]),
        ("ehsr_v4_luma_x2.onnx", eval_dir / "bw_1200x1700_blind.jpg", True, [(256, 16), (384, 10), (384, 8)]),
        ("ehsr_v4_rgb_x3.onnx", eval_dir / "col_480x704_blind.jpg", False, [(192, 12), (256, 12), (256, 10), (256, 8)]),
        ("ehsr_v4_luma_x3.onnx", eval_dir / "bw_480x704_blind.jpg", True, [(192, 12), (256, 10), (256, 8)]),
        ("ehsr_v4_rgb_x4.onnx", eval_dir / "col_480x704_blind.jpg", False, [(192, 16), (192, 10), (192, 8), (224, 10), (256, 10), (256, 8)]),
        ("ehsr_v4_luma_x4.onnx", eval_dir / "bw_480x704_blind.jpg", True, [(192, 16), (256, 10), (256, 8)]),
    ]

    for fname, img_path, is_luma, configs in cases:
        src_onnx = assets_dir / fname
        m0 = onnx.load(str(src_onnx))
        t0 = m0.graph.input[0].type.tensor_type.shape.dim[1].dim_value
        t0_out = m0.graph.output[0].type.tensor_type.shape.dim[1].dim_value
        scale = int(t0_out // t0)

        with Image.open(img_path) as raw:
            im = raw.convert("L" if is_luma else "RGB")
            # Crop 1200x1700 to 768x1024 for fast ORT CPU full-frame reference while still spanning multi-tile 384/256 grids
            if im.width > 768:
                im = im.crop((160, 240, 160 + 768, 240 + 1024))
            arr = np.asarray(im, dtype=np.uint8)
            if is_luma:
                arr = arr[:, :, None]

        h, w, ch = arr.shape
        # Verify 0-bit drift between original tile and retargeted tile on an identical crop
        sess_orig = ort.InferenceSession(str(src_onnx), providers=["CPUExecutionProvider"])
        new_t_check = configs[-1][0]
        m_retarget = retarget_static_nhwc_onnx(src_onnx, new_t_check)
        sess_retarget = ort.InferenceSession(m_retarget.SerializeToString(), providers=["CPUExecutionProvider"])
        test_patch = np.pad(arr[: min(h, t0), : min(w, t0), :], ((0, max(0, new_t_check - min(h, t0))), (0, max(0, new_t_check - min(w, t0))), (0, 0)), mode="edge")
        out_orig = sess_orig.run(None, {"input": test_patch[:t0, :t0, :][None]})[0][0]
        out_ret = sess_retarget.run(None, {"input": test_patch[None]})[0][0]
        # Interior away from border padding must match bit-for-bit (0 diff!)
        margin = 16 * scale
        interior_max_diff = int(np.max(np.abs(out_orig[margin : t0 * scale - margin, margin : t0 * scale - margin].astype(np.int32) - out_ret[margin : t0 * scale - margin, margin : t0 * scale - margin].astype(np.int32))))

        full_bytes = retarget_to_arbitrary_hw_bytes(src_onnx, h, w)
        sess_full = ort.InferenceSession(full_bytes, providers=["CPUExecutionProvider"])
        gt_full = sess_full.run(None, {"input": arr[None]})[0][0]

        print(f"\n=== {fname} (scale={scale}x, test_crop={w}x{h}, bit_exact_interior_diff={interior_max_diff}) ===", flush=True)
        sess_cache: dict[int, ort.InferenceSession] = {}
        for tile_sz, ov in configs:
            if tile_sz not in sess_cache:
                mt = retarget_static_nhwc_onnx(src_onnx, tile_sz)
                sess_cache[tile_sz] = ort.InferenceSession(mt.SerializeToString(), providers=["CPUExecutionProvider"])
            blended, n_tiles, seam_mask = run_tiled_exact_blend(sess_cache[tile_sz], arr, tile_sz, ov, scale)
            # Also report real full-page tile count on target resolution (1200x1700 for 2x, 480x704 for 3x/4x)
            ref_w, ref_h = (1200, 1700) if scale == 2 else (480, 704)
            real_tiles = len(build_axis_slices(ref_w, tile_sz, ov, scale)) * len(build_axis_slices(ref_h, tile_sz, ov, scale))
            full_psnr, full_mae, full_mx = psnr_u8(blended, gt_full)
            seam_psnr, seam_mae, seam_mx = psnr_u8(blended, gt_full, seam_mask)
            print(
                f"  T={tile_sz:3d} ov={ov:2d} | {ref_w}x{ref_h} tiles={real_tiles:2d} | "
                f"Full PSNR={full_psnr:5.2f} dB (MAE={full_mae:.3f}) | "
                f"Seam PSNR={seam_psnr:5.2f} dB (MAE={seam_mae:.3f}, maxDiff={seam_mx})",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--assets-dir", type=Path, default=Path("app/src/main/assets/enhance_models"))
    ap.add_argument("--eval-dir", type=Path, default=Path("E:/wave4_workspace/wave45_device_eval"))
    ap.add_argument("--export-dir", type=Path, default=None)
    ap.add_argument("--tile-2x", type=int, default=320)
    ap.add_argument("--tile-3x", type=int, default=256)
    ap.add_argument("--tile-4x", type=int, default=256)
    args = ap.parse_args()

    if args.audit:
        run_audit(args.assets_dir, args.eval_dir)

    if args.export_dir is not None:
        mapping = {
            "ehsr_v4_rgb_x2.onnx": args.tile_2x,
            "ehsr_v4_luma_x2.onnx": args.tile_2x,
            "ehsr_v4_rgb_x3.onnx": args.tile_3x,
            "ehsr_v4_luma_x3.onnx": args.tile_3x,
            "ehsr_v4_rgb_x4.onnx": args.tile_4x,
            "ehsr_v4_luma_x4.onnx": args.tile_4x,
        }
        for fname, new_t in mapping.items():
            out_p = args.export_dir / fname
            retarget_static_nhwc_onnx(args.assets_dir / fname, new_t, out_p)
            print(f"[Exported] {fname} -> tile={new_t} ({out_p.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
