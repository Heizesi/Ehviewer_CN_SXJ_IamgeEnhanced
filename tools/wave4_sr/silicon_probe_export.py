"""Export Wave 4 candidate architectures as zero-barrier W8A8 NHWC UINT8 ONNX for SM8750 HTP silicon probing."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as onnx_helper, numpy_helper as onnx_numpy_helper, version_converter
from onnxruntime.quantization import CalibrationMethod, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config
from onnxruntime.quantization.shape_inference import quant_pre_process
try:
    import onnxsim
except ImportError:
    onnxsim = None
import torch

from archs import Wave4ArchSpec, build_wave4_model, verify_collapse_exactness


def wrap_io_nhwc_qdq_uint8_any_ch(
    model: onnx.ModelProto,
    tile_size: int,
    scale: int,
    channels: int,
) -> onnx.ModelProto:
    graph = model.graph
    orig_in = graph.input[0].name
    orig_out = graph.output[0].name

    # Rename internal original input/output tensor names to avoid collision with new "input"/"output"
    in_internal = "__w4_orig_in"
    out_internal = "__w4_orig_out"
    for n in graph.node:
        for i, nm in enumerate(n.input):
            if nm == orig_in:
                n.input[i] = in_internal
        for i, nm in enumerate(n.output):
            if nm == orig_out:
                n.output[i] = out_internal

    s_const = onnx_numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), name="__w4_io_scale")
    z_const = onnx_numpy_helper.from_array(np.array(0, dtype=np.uint8), name="__w4_io_zp")
    graph.initializer.extend([s_const, z_const])

    first_q = next((n for n in graph.node if n.op_type == "QuantizeLinear" and len(n.input) > 0 and n.input[0] == in_internal), None)
    first_dq = (
        next((n for n in graph.node if n.op_type == "DequantizeLinear" and len(n.input) > 0 and n.input[0] == first_q.output[0]), None)
        if first_q is not None
        else None
    )
    last_dq = next((n for n in graph.node if n.op_type == "DequantizeLinear" and len(n.output) > 0 and n.output[0] == out_internal), None)
    last_q = (
        next((n for n in graph.node if n.op_type == "QuantizeLinear" and len(n.output) > 0 and n.output[0] == last_dq.input[0]), None)
        if last_dq is not None
        else None
    )

    in_nchw_u8 = "__w4_in_nchw_u8"
    in_trans = onnx_helper.make_node("Transpose", ["input"], [in_nchw_u8], perm=[0, 3, 1, 2], name="__w4_in_tr")
    if first_q is not None and first_dq is not None:
        graph.node.remove(first_q)
        first_dq.input[0] = in_nchw_u8
        first_dq.input[1] = "__w4_io_scale"
        first_dq.input[2] = "__w4_io_zp"
        graph.node.insert(0, in_trans)
    else:
        in_dq = onnx_helper.make_node(
            "DequantizeLinear", [in_nchw_u8, "__w4_io_scale", "__w4_io_zp"], [in_internal], name="__w4_in_dq"
        )
        graph.node.insert(0, in_dq)
        graph.node.insert(0, in_trans)

    if last_q is not None and last_dq is not None:
        last_q.input[1] = "__w4_io_scale"
        last_q.input[2] = "__w4_io_zp"
        out_nchw_u8 = last_q.output[0]
        graph.node.remove(last_dq)
        out_trans = onnx_helper.make_node("Transpose", [out_nchw_u8], ["output"], perm=[0, 2, 3, 1], name="__w4_out_tr")
        graph.node.append(out_trans)
    else:
        out_nchw_u8 = "__w4_out_nchw_u8"
        out_q = onnx_helper.make_node(
            "QuantizeLinear", [out_internal, "__w4_io_scale", "__w4_io_zp"], [out_nchw_u8], name="__w4_out_q"
        )
        out_trans = onnx_helper.make_node("Transpose", [out_nchw_u8], ["output"], perm=[0, 2, 3, 1], name="__w4_out_tr")
        graph.node.extend([out_q, out_trans])

    del graph.input[:]
    del graph.output[:]
    graph.input.append(
        onnx_helper.make_tensor_value_info("input", onnx.TensorProto.UINT8, [1, tile_size, tile_size, channels])
    )
    graph.output.append(
        onnx_helper.make_tensor_value_info(
            "output", onnx.TensorProto.UINT8, [1, tile_size * scale, tile_size * scale, channels]
        )
    )

    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    return model


def export_deploy_model_to_w8a8_onnx(
    deploy_model: torch.nn.Module,
    out_onnx: Path,
    tile_size: int,
    scale: int,
    in_ch: int = 3,
    calib_samples: list[np.ndarray] | None = None,
    init_overrides: dict | None = None,
) -> dict:
    """Export a deploy-ready Wave 4 PyTorch model to pure zero-barrier W8A8 NHWC UINT8 ONNX."""
    deploy_model = deploy_model.eval().cpu().float()
    dummy = torch.zeros(1, in_ch, tile_size, tile_size, dtype=torch.float32)

    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            deploy_model,
            (dummy,),
            buf,
            input_names=["input"],
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    raw = onnx.load_from_string(buf.getvalue())
    if onnxsim is not None:
        sim, ok = onnxsim.simplify(raw)
        assert ok, "onnxsim failed"
    else:
        sim = raw
    if onnxsim is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "export_sr_onnx"))
        from export_sr_2x import rewrite_6d_pixel_unshuffle_to_conv
        sim, _ = rewrite_6d_pixel_unshuffle_to_conv(sim)
    sim = version_converter.convert_version(sim, 21)
    if sim.ir_version > 9:
        sim.ir_version = 9

    if calib_samples is None:
        rng = np.random.default_rng(42)
        calib_samples = [rng.random((1, in_ch, tile_size, tile_size), dtype=np.float32) for _ in range(4)]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        fp32_p = td_p / "fp32.onnx"
        prep_p = td_p / "prep.onnx"
        qdq_p = td_p / "qdq.onnx"
        onnx.save_model(sim, str(fp32_p), save_as_external_data=False)
        quant_pre_process(str(fp32_p), str(prep_p), skip_symbolic_shape=False, skip_optimization=False)

        qcfg = get_qnn_qdq_config(
            model_input=str(prep_p),
            calibration_data_reader=_InputListDataReader("input", calib_samples),
            calibrate_method=CalibrationMethod.Percentile,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            init_overrides=init_overrides or {},
        )
        quantize(str(prep_p), str(qdq_p), qcfg)
        qdq_m = onnx.load(str(qdq_p))

    if qdq_m.ir_version > 9:
        qdq_m.ir_version = 9
    wrapped = wrap_io_nhwc_qdq_uint8_any_ch(qdq_m, tile_size=tile_size, scale=scale, channels=in_ch)
    onnx.checker.check_model(wrapped)

    # Verify tensor ranks <= 5 (QNN ComposeGraph safety)
    max_rank = 0
    for vi in list(wrapped.graph.input) + list(wrapped.graph.output) + list(wrapped.graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            r = len(vi.type.tensor_type.shape.dim)
            max_rank = max(max_rank, r)
            assert r <= 5, f"Tensor {vi.name} has rank {r} > 5!"

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(wrapped, str(out_onnx), save_as_external_data=False)
    params = sum(p.numel() for p in deploy_model.parameters())
    return {
        "path": str(out_onnx),
        "size_bytes": out_onnx.stat().st_size,
        "params": params,
        "max_rank": max_rank,
        "tile_size": tile_size,
        "scale": scale,
        "in_ch": in_ch,
    }


PROBE_CANDIDATES: list[Wave4ArchSpec] = [
    # --- 2x RGB: Compare FullRes vs S2D2, channels, depth, and Tile 256 / 384 / 512 ---
    Wave4ArchSpec("w4_s2d2_c48_b6_x2_t256", "s2d2", channels=48, num_blocks=6, scale=2, in_ch=3, tile_size=256),
    Wave4ArchSpec("w4_s2d2_c48_b6_x2_t384", "s2d2", channels=48, num_blocks=6, scale=2, in_ch=3, tile_size=384),
    Wave4ArchSpec("w4_s2d2_c48_b6_x2_t512", "s2d2", channels=48, num_blocks=6, scale=2, in_ch=3, tile_size=512),
    Wave4ArchSpec("w4_s2d2_c64_b8_x2_t384", "s2d2", channels=64, num_blocks=8, scale=2, in_ch=3, tile_size=384),
    Wave4ArchSpec("w4_s2d2_c64_b10_res_x2_t384", "s2d2", channels=64, num_blocks=10, scale=2, in_ch=3, tile_size=384, use_residual_skip=True),
    Wave4ArchSpec("w4_full_c32_b6_x2_t256", "fullres", channels=32, num_blocks=6, scale=2, in_ch=3, tile_size=256),
    Wave4ArchSpec("w4_full_c32_b6_x2_t384", "fullres", channels=32, num_blocks=6, scale=2, in_ch=3, tile_size=384),
    Wave4ArchSpec("w4_full_c48_b8_x2_t256", "fullres", channels=48, num_blocks=8, scale=2, in_ch=3, tile_size=256),
    Wave4ArchSpec("w4_full_c48_b8_x2_t384", "fullres", channels=48, num_blocks=8, scale=2, in_ch=3, tile_size=384),
    # --- 3x RGB: Compare S2D2 DepthToSpace(6) vs S2D2 two-stage vs FullRes DepthToSpace(3) ---
    Wave4ArchSpec("w4_s2d2_c48_b6_x3_t256", "s2d2", channels=48, num_blocks=6, scale=3, in_ch=3, tile_size=256),
    Wave4ArchSpec("w4_s2d2_c64_b8_x3_t256", "s2d2", channels=64, num_blocks=8, scale=3, in_ch=3, tile_size=256),
    Wave4ArchSpec("w4_s2d2ts_c64_b8_x3_t256", "s2d2_two_stage", channels=64, num_blocks=8, scale=3, in_ch=3, tile_size=256),
    Wave4ArchSpec("w4_full_c32_b6_x3_t256", "fullres", channels=32, num_blocks=6, scale=3, in_ch=3, tile_size=256),
    # --- 4x RGB: Compare S2D2 DepthToSpace(8) vs S2D2 two-stage vs FullRes DepthToSpace(4) ---
    Wave4ArchSpec("w4_s2d2_c48_b6_x4_t256", "s2d2", channels=48, num_blocks=6, scale=4, in_ch=3, tile_size=256),
    Wave4ArchSpec("w4_s2d2_c64_b8_x4_t256", "s2d2", channels=64, num_blocks=8, scale=4, in_ch=3, tile_size=256),
    Wave4ArchSpec("w4_s2d2ts_c64_b8_x4_t256", "s2d2_two_stage", channels=64, num_blocks=8, scale=4, in_ch=3, tile_size=256),
    Wave4ArchSpec("w4_full_c32_b6_x4_t192", "fullres", channels=32, num_blocks=6, scale=4, in_ch=3, tile_size=192),
    # --- 1-Channel Monochrome Luma (2x & 4x) ---
    Wave4ArchSpec("w4_luma_s2d2_c48_b6_x2_t384", "s2d2", channels=48, num_blocks=6, scale=2, in_ch=1, tile_size=384),
    Wave4ArchSpec("w4_luma_s2d2_c48_b6_x2_t512", "s2d2", channels=48, num_blocks=6, scale=2, in_ch=1, tile_size=512),
    Wave4ArchSpec("w4_luma_full_c32_b6_x2_t384", "fullres", channels=32, num_blocks=6, scale=2, in_ch=1, tile_size=384),
    Wave4ArchSpec("w4_luma_s2d2_c48_b6_x4_t256", "s2d2", channels=48, num_blocks=6, scale=4, in_ch=1, tile_size=256),
]


def main() -> None:
    out_dir = Path("E:/wave4_workspace/probe_onnx")
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in PROBE_CANDIDATES:
        diff = verify_collapse_exactness(spec)
        deploy_m = build_wave4_model(spec, deploy=False).eval().collapse_to_deploy()
        info = export_deploy_model_to_w8a8_onnx(
            deploy_m,
            out_dir / f"{spec.name}.onnx",
            tile_size=spec.tile_size,
            scale=spec.scale,
            in_ch=spec.in_ch,
        )
        print(
            f"[OK] {spec.name:30s} collapse={diff:.1e} params={info['params']:7d} "
            f"onnx={info['size_bytes']/1024:6.1f}KB rank<={info['max_rank']} "
            f"ch={spec.in_ch} s={spec.scale}x t={spec.tile_size}"
        )


if __name__ == "__main__":
    main()
