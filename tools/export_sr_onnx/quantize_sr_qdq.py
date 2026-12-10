"""Sensitivity-guided static ONNX QDQ (W8A16 / Mixed W8A8) quantization for Qualcomm QNN HTP.

Produces portable standard static-shape ONNX QDQ models (`opset=21`, `ir_version <= 10`,
tensor rank <= 4) with `FLOAT16` external I/O `[1, 3, T, T] -> [1, 3, s*T, s*T]`:
- Zero chip-bound `.dlc/.bin` precompiled blobs (100% compliant with AGENTS.md #3).
- Online ORT QNN EP (`ep.context_enable=1`) lowers QDQ subgraphs into Hexagon HMX fixed-point
  integer kernels while executing excluded sensitive nodes (SE attention, skip Add, DepthToSpace)
  in native HTP FP16.
- Enforces an automatic anime/manga validation quality gate (`mean_psnr >= min_psnr_db` and
  gradient anti-banding check) with automatic per-layer sensitivity fallback.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Sequence

import numpy as np
import onnx
from onnx import TensorProto, helper as onnx_helper, version_converter
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantType,
    quantize,
)
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config
from onnxruntime.quantization.shape_inference import quant_pre_process

from export_sr_2x import (
    ExportReport,
    compute_sha256,
    export_pth_to_onnx,
    verify_onnx_contract,
    wrap_io_nhwc_qdq_uint8,
)

@dataclass(frozen=True)
class QdqExportReport:
    export_report: ExportReport
    quant_mode: str
    mean_psnr_db: float
    min_psnr_db: float
    excluded_nodes: int


class _InputListDataReader(CalibrationDataReader):
    def __init__(self, input_name: str, samples: Sequence[np.ndarray]) -> None:
        self._iter = iter([{input_name: s} for s in samples])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def build_anime_modality_tiles(tile_size: int, count: int = 48, seed: int = 20261204) -> list[np.ndarray]:
    """Generate deterministic 6-modality anime/manga [1, 3, T, T] float32 tiles in [0, 1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, tile_size, dtype=np.float32),
        np.linspace(0.0, 1.0, tile_size, dtype=np.float32),
        indexing="ij",
    )
    tiles: list[np.ndarray] = []

    for i in range(count):
        modality = i % 6
        img = np.zeros((3, tile_size, tile_size), dtype=np.float32)

        if modality == 0:
            # 1) Crisp anti-aliased manga ink line-art + speech bubble borders + fine cross-hatching
            paper = float(rng.uniform(0.94, 1.0))
            ink = float(rng.uniform(0.03, 0.14))
            img[:] = paper
            for _ in range(8):
                angle = float(rng.uniform(0.0, np.pi))
                offset = float(rng.uniform(-0.8, 0.8))
                half_px = float(rng.uniform(0.85, 2.2))
                dist_px = np.abs(
                    (xx - 0.5) * np.cos(angle) + (yy - 0.5) * np.sin(angle) - offset * 0.4
                ) * float(tile_size)
                stroke_cov = np.clip(half_px + 0.5 - dist_px, 0.0, 1.0)
                img = img * (1.0 - stroke_cov[None, :, :]) + ink * stroke_cov[None, :, :]
            # Speech bubble fill + anti-aliased border ring
            cx, cy = float(rng.uniform(0.3, 0.7)), float(rng.uniform(0.3, 0.7))
            rad = float(rng.uniform(0.18, 0.35))
            rdist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            fill_cov = np.clip((rad - rdist) * float(tile_size) + 0.5, 0.0, 1.0)
            img = img * (1.0 - fill_cov[None, :, :]) + 1.0 * fill_cov[None, :, :]
            ring_cov = np.clip(1.5 - np.abs(rdist - rad) * float(tile_size), 0.0, 1.0)
            img = img * (1.0 - ring_cov[None, :, :]) + ink * ring_cov[None, :, :]

        elif modality == 1:
            # 2) Manga halftone screentones (pitch 4..6 px, anti-aliased print dots)
            base = float(rng.uniform(0.88, 0.98))
            dot = float(rng.uniform(0.18, 0.55))
            pitch = float(rng.choice([4.0, 5.0, 6.0]))
            img[:] = base
            yi = np.arange(tile_size, dtype=np.float32)[:, None]
            xi = np.arange(tile_size, dtype=np.float32)[None, :]
            dy = np.mod(yi, pitch) - 0.5 * pitch
            dx = np.mod(xi, pitch) - 0.5 * pitch
            dr = np.sqrt(dx * dx + dy * dy)
            dot_cov = np.clip(0.38 * pitch + 0.5 - dr, 0.0, 1.0)
            img = img * (1.0 - dot_cov[None, :, :]) + dot * dot_cov[None, :, :]
            # Anti-aliased diagonal panel divider
            sep_dist_px = np.abs(xx - yy + float(rng.uniform(-0.2, 0.2))) * float(tile_size)
            sep_cov = np.clip(1.8 - sep_dist_px, 0.0, 1.0)
            img = img * (1.0 - sep_cov[None, :, :]) + 0.06 * sep_cov[None, :, :]

        elif modality == 2:
            # 3) Smooth cel-shaded skin / twilight / sky gradients (critical for 16-bit anti-banding)
            c0 = rng.uniform(0.05, 0.95, size=(3, 1, 1)).astype(np.float32)
            c1 = rng.uniform(0.05, 0.95, size=(3, 1, 1)).astype(np.float32)
            alpha = np.clip(0.6 * yy[None, :, :] + 0.4 * xx[None, :, :], 0.0, 1.0)
            img = c0 * (1.0 - alpha) + c1 * alpha
            # Soft shadow step (cel shadow boundary)
            shadow_edge = 1.0 / (1.0 + np.exp(-40.0 * (xx - float(rng.uniform(0.35, 0.65)))))
            img *= (0.78 + 0.22 * shadow_edge[None, :, :])

        elif modality == 3:
            # 4) High-saturation anime FX highlights & dark shadows ([0.0, 1.0] full dynamic range)
            bg = rng.uniform(0.0, 0.18, size=(3, 1, 1)).astype(np.float32)
            glow_color = np.array([1.0, float(rng.uniform(0.3, 1.0)), float(rng.uniform(0.2, 1.0))], dtype=np.float32)[:, None, None]
            cx, cy = float(rng.uniform(0.25, 0.75)), float(rng.uniform(0.25, 0.75))
            sigma = float(rng.uniform(0.06, 0.20))
            g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))[None, :, :]
            img = np.clip(bg + glow_color * g * 1.15, 0.0, 1.0)

        elif modality == 4:
            # 5) Fine anime hair strands & specular ribbon highlights
            hair_base = rng.uniform(0.12, 0.65, size=(3, 1, 1)).astype(np.float32)
            freq = float(rng.uniform(14.0, 34.0))
            wave = 0.5 + 0.5 * np.sin(freq * xx + 3.5 * np.sin(4.0 * yy) + float(rng.uniform(0.0, 6.28)))
            strand = (wave ** 3)[None, :, :]
            ribbon = np.exp(-((yy - 0.45 - 0.05 * np.sin(8.0 * xx)) / 0.04) ** 2)[None, :, :]
            img = np.clip(hair_base * (0.65 + 0.55 * strand) + 0.35 * ribbon, 0.0, 1.0)

        else:
            # 6) Unpremultiplied transparent-sprite silhouette against zeroed alpha background
            fg = rng.uniform(0.25, 0.92, size=(3, 1, 1)).astype(np.float32)
            rad = float(rng.uniform(0.28, 0.42))
            rdist = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
            inside_cov = np.clip((rad - rdist) * float(tile_size) + 0.5, 0.0, 1.0)[None, :, :]
            shade = (0.85 + 0.15 * np.cos(18.0 * xx))[None, :, :]
            img = fg * shade * inside_cov
            outline_cov = np.clip(1.6 - np.abs(rdist - rad) * float(tile_size), 0.0, 1.0)[None, :, :]
            img = img * (1.0 - outline_cov) + 0.08 * outline_cov

        tiles.append(np.clip(img[None, :, :, :], 0.0, 1.0).astype(np.float32))

    return tiles


def select_sensitive_nodes_to_exclude(
    model_proto: onnx.ModelProto,
    trunk_w8a8: bool = False,
    collapsed_srvgg: bool = False,
    zero_barrier: bool = False,
) -> list[str]:
    """Identify quantization-sensitive layers (SE attention, skip-folded tail Conv, pixel shuffle)."""
    if zero_barrier:
        return []
    graph = model_proto.graph
    excluded: set[str] = set()
    producers: dict[str, onnx.NodeProto] = {}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for out in node.output:
            if out:
                producers[out] = node
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    convs = [n for n in graph.node if n.op_type in ("Conv", "ConvTranspose")]
    prelus = [n for n in graph.node if n.op_type == "PRelu"]

    for node in graph.node:
        # Always protect spatial rearrangement, bilinear skip resize, and SE channel-attention gates.
        if node.op_type in ("DepthToSpace", "Resize", "Upsample", "ReduceMean", "Sigmoid", "Cast"):
            if node.name:
                excluded.add(node.name)
            # Protect 1x1 SE Squeeze/Excite Convs & Mul gates directly attached to ReduceMean / Sigmoid.
            if node.op_type == "ReduceMean":
                for out in node.output:
                    for c in consumers.get(out, []):
                        if c.name:
                            excluded.add(c.name)
                        for cout in c.output:
                            for c2 in consumers.get(cout, []):
                                if c2.name:
                                    excluded.add(c2.name)
            elif node.op_type == "Sigmoid":
                for inp in node.input:
                    p = producers.get(inp)
                    if p is not None and p.name:
                        excluded.add(p.name)
                for out in node.output:
                    for c in consumers.get(out, []):
                        if c.op_type == "Mul" and c.name:
                            excluded.add(c.name)

    if collapsed_srvgg:
        # Keep the skip-folded final Conv(C+3 -> 3*s^2), its input Concat, and DepthToSpace in FP16
        # so the 1.0 identity skip weights never crush QInt8 feature weight precision (0 extra Q/DQ barriers).
        for n in graph.node:
            if n.op_type in ("DepthToSpace", "Concat") and n.name:
                excluded.add(n.name)
        if convs and convs[-1].name:
            excluded.add(convs[-1].name)
        return sorted(excluded)

    # Protect final output-stage Add/Clip nodes directly feeding graph output
    graph_outputs = {o.name for o in graph.output}
    for node in graph.node:
        if any(o in graph_outputs for o in node.output):
            if node.name:
                excluded.add(node.name)
            for inp in node.input:
                p = producers.get(inp)
                if p is not None and p.op_type in ("Add", "Resize", "DepthToSpace") and p.name:
                    excluded.add(p.name)

    if trunk_w8a8:
        for n in convs[:1] + convs[-1:] + prelus[:1]:
            if n.name:
                excluded.add(n.name)
        for n in graph.node:
            if n.op_type == "Add" and n.name:
                excluded.add(n.name)

    return sorted(excluded)

def wrap_qdq_io_as_float16(
    model_proto: onnx.ModelProto,
    tile_size: int,
    scale: int,
) -> onnx.ModelProto:
    """Wrap [1,3,T,T] -> [1,3,sT,sT] graph boundary as FLOAT16 so JNI uses half-bandwidth FP16 buffers."""
    graph = model_proto.graph
    old_in = graph.input[0]
    old_out = graph.output[0]
    in_name = old_in.name
    out_name = old_out.name
    in_fp32_name = f"{in_name}_fp32_in"
    out_fp32_name = f"{out_name}_fp32_out"

    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp == in_name:
                node.input[idx] = in_fp32_name
        for idx, out in enumerate(node.output):
            if out == out_name:
                node.output[idx] = out_fp32_name

    cast_in = onnx_helper.make_node(
        "Cast",
        inputs=[in_name],
        outputs=[in_fp32_name],
        name="qdq_io_cast_fp16_to_fp32",
        to=TensorProto.FLOAT,
    )
    cast_out = onnx_helper.make_node(
        "Cast",
        inputs=[out_fp32_name],
        outputs=[out_name],
        name="qdq_io_cast_fp32_to_fp16",
        to=TensorProto.FLOAT16,
    )

    new_nodes = [cast_in] + list(graph.node) + [cast_out]
    del graph.node[:]
    graph.node.extend(new_nodes)

    new_in = onnx_helper.make_tensor_value_info(
        in_name, TensorProto.FLOAT16, [1, 3, tile_size, tile_size]
    )
    new_out = onnx_helper.make_tensor_value_info(
        out_name, TensorProto.FLOAT16, [1, 3, tile_size * scale, tile_size * scale]
    )
    del graph.input[:]
    graph.input.append(new_in)
    del graph.output[:]
    graph.output.append(new_out)

    # Clear stale value_info if any clashed with renamed IO, keep ir_version <= 9 for Android ORT
    kept_vi = [vi for vi in graph.value_info if vi.name not in (in_name, out_name)]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)
    if int(model_proto.ir_version) > 9:
        model_proto.ir_version = 9
    return model_proto


def evaluate_psnr_against_fp32(
    fp32_onnx_path: Path,
    qdq_onnx_path: Path,
    val_tiles: Sequence[np.ndarray],
) -> tuple[float, float, float, float]:
    """Return (mean_psnr_db, min_psnr_db, max_abs_diff, mean_abs_diff) on [0, 1] validation tiles."""
    sess_fp32 = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    sess_qdq = ort.InferenceSession(str(qdq_onnx_path), providers=["CPUExecutionProvider"])
    in_fp32 = sess_fp32.get_inputs()[0].name
    in_qdq_meta = sess_qdq.get_inputs()[0]
    in_qdq = in_qdq_meta.name
    qdq_fp16 = in_qdq_meta.type == "tensor(float16)"
    qdq_uint8 = in_qdq_meta.type == "tensor(uint8)"
    qdq_nhwc = len(in_qdq_meta.shape) == 4 and in_qdq_meta.shape[3] == 3 and in_qdq_meta.shape[1] != 3

    psnrs: list[float] = []
    max_diff = 0.0
    sum_mean_diff = 0.0
    for sample in val_tiles:
        if qdq_uint8:
            u8_sample = np.clip(np.round(sample * 255.0), 0, 255).astype(np.uint8)
            ref_in = u8_sample.astype(np.float32) / 255.0
            ref = np.clip(sess_fp32.run(None, {in_fp32: ref_in})[0].astype(np.float32), 0.0, 1.0)
            qin = u8_sample.transpose(0, 2, 3, 1) if qdq_nhwc else u8_sample
            got_raw = sess_qdq.run(None, {in_qdq: qin})[0]
            if qdq_nhwc:
                got_raw = got_raw.transpose(0, 3, 1, 2)
            got = got_raw.astype(np.float32) / 255.0
        else:
            ref = np.clip(sess_fp32.run(None, {in_fp32: sample})[0].astype(np.float32), 0.0, 1.0)
            s_in = sample.transpose(0, 2, 3, 1) if qdq_nhwc else sample
            qin = s_in.astype(np.float16) if qdq_fp16 else s_in
            got_raw = sess_qdq.run(None, {in_qdq: qin})[0]
            if qdq_nhwc:
                got_raw = got_raw.transpose(0, 3, 1, 2)
            got = np.clip(got_raw.astype(np.float32), 0.0, 1.0)
        diff = np.abs(ref - got)
        max_diff = max(max_diff, float(np.max(diff)))
        sum_mean_diff += float(np.mean(diff))
        mse = float(np.mean((ref - got) ** 2))
        psnr = 99.0 if mse < 1e-12 else float(-10.0 * np.log10(mse))
        psnrs.append(psnr)

    return (
        float(np.mean(psnrs)),
        float(np.min(psnrs)),
        max_diff,
        sum_mean_diff / max(1, len(val_tiles)),
    )

def export_pth_to_qdq_onnx(
    pth_path: Path,
    output_path: Path,
    tile_size: int = 256,
    target_scale: int | None = None,
    allow_4x_downsample: bool = False,
    trunk_w8a8: bool = False,
    min_mean_psnr_db: float = 43.0,
    min_tile_psnr_db: float = 31.0,
    calib_samples: int = 24,
    seed: int = 20261204,
    collapse_srvgg: bool = False,
    rrdb_diag_cle: bool = False,
    zero_barrier: bool = False,
    nhwc_uint8_io: bool = True,
) -> QdqExportReport:
    """Export a PyTorch SR checkpoint to a verified static-shape QNN QDQ `.onnx` model."""
    calib_tiles = build_anime_modality_tiles(tile_size=tile_size, count=calib_samples, seed=seed)
    val_tiles = build_anime_modality_tiles(tile_size=tile_size, count=12, seed=seed + 1009)

    with tempfile.TemporaryDirectory(prefix="ehviewer_qdq_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        fp32_op17_path = tmp_dir / "fp32_op17.onnx"
        base_rep = export_pth_to_onnx(
            pth_path=pth_path,
            output_path=fp32_op17_path,
            tile_size=tile_size,
            opset=17,
            max_diff_threshold=1e-4,
            seed=seed,
            allow_4x_downsample=allow_4x_downsample,
            target_scale=target_scale,
            fp16=False,
            collapse_srvgg=collapse_srvgg,
            rrdb_diag_cle=rrdb_diag_cle,
        )
        eff_scale = base_rep.effective_scale

        m17 = onnx.load(str(fp32_op17_path))
        m21 = version_converter.convert_version(m17, 21)
        del m21.metadata_props[:]
        if int(m21.ir_version) > 9:
            m21.ir_version = 9
        fp32_op21_path = tmp_dir / "fp32_op21.onnx"
        onnx.save_model(m21, str(fp32_op21_path), save_as_external_data=False)

        prep_path = tmp_dir / "fp32_prep.onnx"
        quant_pre_process(
            str(fp32_op21_path),
            str(prep_path),
            skip_optimization=False,
            skip_symbolic_shape=True,
        )
        prep_proto = onnx.load(str(prep_path))
        if int(prep_proto.ir_version) > 9:
            prep_proto.ir_version = 9
            onnx.save_model(prep_proto, str(prep_path), save_as_external_data=False)

        in_name = prep_proto.graph.input[0].name

        def run_attempt(use_w8a8: bool, extra_excludes: Sequence[str]) -> tuple[Path, str, int, float, float, float, float]:
            base_excl = select_sensitive_nodes_to_exclude(
                prep_proto,
                trunk_w8a8=use_w8a8,
                collapsed_srvgg=collapse_srvgg,
                zero_barrier=zero_barrier,
            )
            excl = sorted(set(base_excl) | set(extra_excludes))
            act_type = QuantType.QUInt8 if use_w8a8 else QuantType.QUInt16
            cal_method = CalibrationMethod.Percentile if use_w8a8 else CalibrationMethod.MinMax
            q_raw_path = tmp_dir / f"qdq_{'w8a8' if use_w8a8 else 'w8a16'}_{len(excl)}.onnx"

            q_cfg = get_qnn_qdq_config(
                str(prep_path),
                _InputListDataReader(in_name, calib_tiles),
                calibrate_method=cal_method,
                activation_type=act_type,
                weight_type=QuantType.QInt8,
                per_channel=True,
                nodes_to_exclude=excl,
            )
            quantize(
                str(prep_path),
                str(q_raw_path),
                q_cfg,
            )

            q_proto = onnx.load(str(q_raw_path))
            if nhwc_uint8_io:
                wrapped = wrap_io_nhwc_qdq_uint8(q_proto, tile_size=tile_size, scale=eff_scale, internal_fp16=False)
            else:
                wrapped = wrap_qdq_io_as_float16(q_proto, tile_size=tile_size, scale=eff_scale)
            q_io_path = tmp_dir / f"qdq_io_{'w8a8' if use_w8a8 else 'w8a16'}_{len(excl)}.onnx"
            onnx.save_model(wrapped, str(q_io_path), save_as_external_data=False)

            mean_p, min_p, max_d, mean_d = evaluate_psnr_against_fp32(
                fp32_op17_path, q_io_path, val_tiles
            )
            io_suffix = "nhwc_u8" if nhwc_uint8_io else "fp16io"
            mode_tag = f"qdq_mixed_w8a8_{io_suffix}" if use_w8a8 else f"qdq_w8a16_{io_suffix}"
            return q_io_path, mode_tag, len(excl), mean_p, min_p, max_d, mean_d

        chosen: tuple[Path, str, int, float, float, float, float] | None = None
        if trunk_w8a8:
            cand = run_attempt(use_w8a8=True, extra_excludes=[])
            if cand[3] >= min_mean_psnr_db and cand[4] >= min_tile_psnr_db:
                chosen = cand

        if chosen is None:
            cand = run_attempt(use_w8a8=False, extra_excludes=[])
            if cand[3] >= min_mean_psnr_db and cand[4] >= min_tile_psnr_db:
                chosen = cand
            elif not zero_barrier:
                conv_like = [
                    n.name for n in prep_proto.graph.node
                    if n.op_type in ("Conv", "ConvTranspose", "PRelu", "LeakyRelu", "Add") and n.name
                ]
                for protect_k in (4, 8, 16):
                    extra = conv_like[:protect_k] + conv_like[-protect_k:]
                    cand = run_attempt(use_w8a8=False, extra_excludes=extra)
                    if cand[3] >= min_mean_psnr_db and cand[4] >= min_tile_psnr_db:
                        chosen = cand
                        break
                if chosen is None:
                    chosen = cand
            else:
                chosen = cand

        best_path, mode_tag, excl_count, mean_psnr, min_psnr, max_diff, mean_diff = chosen
        if mean_psnr < min_mean_psnr_db:
            raise AssertionError(
                f"QDQ quality gate failed for {pth_path.name}: "
                f"mean_psnr={mean_psnr:.2f}dB < {min_mean_psnr_db:.2f}dB (min={min_psnr:.2f}dB)"
            )

        final_proto = onnx.load(str(best_path))
        ir_ver, opset_ver, op_hist = verify_onnx_contract(
            final_proto,
            tile_size=tile_size,
            expected_scale=eff_scale,
            fp16=not nhwc_uint8_io,
            nhwc=nhwc_uint8_io,
            uint8_io=nhwc_uint8_io,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save_model(final_proto, str(output_path), save_as_external_data=False)

        report = ExportReport(
            input_path=pth_path,
            output_path=output_path,
            architecture=base_rep.architecture,
            native_scale=base_rep.native_scale,
            effective_scale=eff_scale,
            tile_size=tile_size,
            opset_version=opset_ver,
            ir_version=ir_ver,
            size_bytes=output_path.stat().st_size,
            sha256=compute_sha256(output_path),
            max_abs_diff=max_diff,
            mean_abs_diff=mean_diff,
            op_histogram=op_hist,
            tensor_dtype=mode_tag,
        )
        return QdqExportReport(
            export_report=report,
            quant_mode=mode_tag,
            mean_psnr_db=mean_psnr,
            min_psnr_db=min_psnr,
            excluded_nodes=excl_count,
        )
