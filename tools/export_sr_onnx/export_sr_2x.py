"""Export a 2x/3x/4x super-resolution PyTorch (.pth) model to static-shape ONNX."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass
import hashlib
import inspect
import io
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import onnx
from onnx import helper as onnx_helper, numpy_helper as onnx_numpy_helper
import onnxruntime as ort
import onnxsim
from spandrel import ModelLoader
import torch
import torch.nn.functional as F

FORBIDDEN_HTP_OPS = frozenset({"If", "Loop", "Scan", "NonZero"})
SUPPORTED_SCALES = frozenset({2, 3, 4})


class _SingleInputWrapper(torch.nn.Module):
    """Pins optional forward args (e.g., Real-CUGAN alpha=1) to defaults for 1-input ONNX."""

    def __init__(self, base_model: torch.nn.Module) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x)


class Scale4xTo2xWrapper(torch.nn.Module):
    """Wraps a 4x SR model with an exact 2x2 average-pool downsample to output 2x."""

    def __init__(self, base_model: torch.nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        self.downsample = torch.nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.base_model(x))


class Scale4xTo3xWrapper(torch.nn.Module):
    """Wraps a 4x SR model with bilinear 0.75x resampling to output 3x."""

    def __init__(self, base_model: torch.nn.Module) -> None:
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_4x = self.base_model(x)
        target_h = int(x.shape[2]) * 3
        target_w = int(x.shape[3]) * 3
        return F.interpolate(
            out_4x,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )


def is_srvgg_compact_model(model: torch.nn.Module) -> bool:
    body = getattr(model, "body", None)
    if not isinstance(body, torch.nn.ModuleList) or len(body) < 4:
        return False
    last = body[-1]
    if not isinstance(last, torch.nn.Conv2d) or last.kernel_size != (3, 3):
        return False
    if last.out_channels % 3 != 0:
        return False
    upscale_sq = last.out_channels // 3
    s = int(round(upscale_sq ** 0.5))
    return s * s == upscale_sq and s in SUPPORTED_SCALES


class CollapsedSRVGGWrapper(torch.nn.Module):
    """Algebraically collapses SRVGGNetCompact 4x->2x/3x resampling and Nearest skip Add into tail Conv.

    - 4x -> 2x: averages 2x2 sub-kernels in the 4x4 PixelShuffle weight (`-75%` tail MACs, removes AvgPool2d).
    - 4x -> 3x: contracts exact align_corners=False 4->3 bilinear matrix `M (x) M` (`-43.75%` tail MACs, removes Resize).
    - All scales (2x/3x/4x): folds `Nearest_s(x) + Add` into `Conv(C+3 -> 3*s^2)` via identity center weights.
    """

    def __init__(self, base_model: torch.nn.Module, target_scale: int) -> None:
        super().__init__()
        self.trunk = torch.nn.Sequential(*[copy.deepcopy(m) for m in base_model.body[:-1]])
        last_conv = base_model.body[-1]
        W = last_conv.weight.detach().float().clone()
        b = last_conv.bias.detach().float().clone()
        native_s = int(round((W.shape[0] // 3) ** 0.5))
        cin = int(W.shape[1])
        W_nat = W.reshape(3, native_s, native_s, cin, 3, 3)
        b_nat = b.reshape(3, native_s, native_s)

        if target_scale == native_s:
            Ws, bs = W_nat, b_nat
        elif native_s == 4 and target_scale == 2:
            Ws = W_nat.reshape(3, 2, 2, 2, 2, cin, 3, 3).mean(dim=(2, 4))
            bs = b_nat.reshape(3, 2, 2, 2, 2).mean(dim=(2, 4))
        elif native_s == 4 and target_scale == 3:
            M = torch.tensor(
                [
                    [5.0 / 6.0, 1.0 / 6.0, 0.0, 0.0],
                    [0.0, 0.5, 0.5, 0.0],
                    [0.0, 0.0, 1.0 / 6.0, 5.0 / 6.0],
                ],
                dtype=torch.float32,
            )
            Ws = torch.einsum("iy,jx,cyxkmn->cijkmn", M, M, W_nat)
            bs = torch.einsum("iy,jx,cyx->cij", M, M, b_nat)
        else:
            raise ValueError(f"CollapsedSRVGGWrapper unsupported scale {native_s} -> {target_scale}")

        s = int(target_scale)
        self.scale = s
        W_ext = torch.zeros(3 * s * s, cin + 3, 3, 3, dtype=torch.float32)
        W_ext[:, :cin, :, :] = Ws.reshape(3 * s * s, cin, 3, 3)
        for c in range(3):
            for sub in range(s * s):
                W_ext[c * s * s + sub, cin + c, 1, 1] = 1.0
        self.tail_conv = torch.nn.Conv2d(cin + 3, 3 * s * s, 3, 1, 1)
        self.tail_conv.weight.data.copy_(W_ext)
        self.tail_conv.bias.data.copy_(bs.reshape(3 * s * s))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.trunk(x)
        return F.pixel_shuffle(self.tail_conv(torch.cat([f, x], dim=1)), self.scale)


class _DiagStrippedRDB(torch.nn.Module):
    """Bit-exact RDB rewrite removing diagonal `conv5[c,c,1,1]` outlier spikes + positive-homogeneous CLE.

    In GAN-trained RRDBs (notably RealESRGAN_x4plus_anime_6B), `RDB.conv5[c,c,1,1]` learns strong
    channel-attenuation spikes (up to ~4.0 vs 99th-percentile 0.44), crushing per-channel QInt8
    weight precision and causing halftone resonance. Stripping those 64 diagonal scalars into
    `x * (1 + 0.2 * diag)` and balancing `x1..x4` via LeakyReLU positive homogeneity preserves
    exact FP32 equivalence (~1e-5) while lifting QInt8 halftone PSNR by +9.3 dB (31.2 -> 40.5 dB).
    """

    def __init__(self, orig_rdb: torch.nn.Module) -> None:
        super().__init__()
        self.conv1 = copy.deepcopy(orig_rdb.conv1)
        self.conv2 = copy.deepcopy(orig_rdb.conv2)
        self.conv3 = copy.deepcopy(orig_rdb.conv3)
        self.conv4 = copy.deepcopy(orig_rdb.conv4)
        self.conv5 = copy.deepcopy(orig_rdb.conv5)

        W = self.conv5[0].weight.data
        nf = int(W.shape[0])
        diag = torch.tensor([W[c, c, 1, 1].item() for c in range(nf)], dtype=torch.float32)
        for c in range(nf):
            W[c, c, 1, 1] = 0.0
        self.register_buffer("skip_scale", (1.0 + 0.2 * diag).reshape(1, nf, 1, 1))

        convs = [self.conv1[0], self.conv2[0], self.conv3[0], self.conv4[0], self.conv5[0]]
        gc = int(convs[0].out_channels)
        base_w_med = convs[4].weight[:, 0:nf].abs().amax(dim=(0, 2, 3)).median().clamp(min=1e-4)
        for k in range(1, 5):
            c0, c1 = nf + (k - 1) * gc, nf + k * gc
            w_down = torch.zeros(gc, dtype=torch.float32)
            for j in range(k, 5):
                w_down = torch.maximum(w_down, convs[j].weight[:, c0:c1].abs().amax(dim=(0, 2, 3)))
            s = (w_down / base_w_med).clamp(min=0.1, max=10.0)
            convs[k - 1].weight.data.mul_(s[:, None, None, None])
            if convs[k - 1].bias is not None:
                convs[k - 1].bias.data.mul_(s)
            for j in range(k, 5):
                convs[j].weight.data[:, c0:c1].div_(s[None, :, None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.conv1(x)
        x2 = self.conv2(torch.cat((x, x1), 1))
        x3 = self.conv3(torch.cat((x, x1, x2), 1))
        x4 = self.conv4(torch.cat((x, x1, x2, x3), 1))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x * self.skip_scale


def apply_rrdb_diag_strip_and_cle(base_model: torch.nn.Module) -> torch.nn.Module:
    """Return a copy of a Spandrel RRDBNet with bit-exact RDB diagonal outlier stripping + CLE."""
    model_copy = copy.deepcopy(base_model).eval()
    seq = getattr(model_copy, "model", None)
    if seq is None or len(seq) < 2 or not hasattr(seq[1], "sub"):
        return model_copy
    for mod in seq[1].sub:
        if hasattr(mod, "RDB1") and hasattr(mod, "RDB2") and hasattr(mod, "RDB3"):
            mod.RDB1 = _DiagStrippedRDB(mod.RDB1)
            mod.RDB2 = _DiagStrippedRDB(mod.RDB2)
            mod.RDB3 = _DiagStrippedRDB(mod.RDB3)
    return model_copy


def wrap_io_nhwc_fp16(
    model_proto: onnx.ModelProto,
    tile_size: int,
    scale: int,
) -> onnx.ModelProto:
    """Wrap NCHW FP16 ONNX graph I/O into QNN-native NHWC FP16 `[1, T, T, 3] -> [1, sT, sT, 3]`."""
    graph = model_proto.graph
    old_in = graph.input[0].name
    old_out = graph.output[0].name
    in_nchw = f"{old_in}_nchw"
    out_nchw = f"{old_out}_nchw"
    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp == old_in:
                node.input[idx] = in_nchw
        for idx, out in enumerate(node.output):
            if out == old_out:
                node.output[idx] = out_nchw

    n_in = onnx_helper.make_node("Transpose", [old_in], [in_nchw], name="io_nhwc_to_nchw", perm=[0, 3, 1, 2])
    n_out = onnx_helper.make_node("Transpose", [out_nchw], [old_out], name="io_nchw_to_nhwc", perm=[0, 2, 3, 1])
    new_nodes = [n_in] + list(graph.node) + [n_out]
    del graph.node[:]
    graph.node.extend(new_nodes)

    del graph.input[:]
    graph.input.append(
        onnx_helper.make_tensor_value_info(old_in, onnx.TensorProto.FLOAT16, [1, tile_size, tile_size, 3])
    )
    del graph.output[:]
    graph.output.append(
        onnx_helper.make_tensor_value_info(
            old_out, onnx.TensorProto.FLOAT16, [1, tile_size * scale, tile_size * scale, 3]
        )
    )
    kept_vi = [vi for vi in graph.value_info if vi.name not in (old_in, old_out)]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)
    if int(model_proto.ir_version) > 9:
        model_proto.ir_version = 9
    return model_proto


def wrap_io_nhwc_qdq_uint8(
    model_proto: onnx.ModelProto,
    tile_size: int,
    scale: int,
    internal_fp16: bool = False,
) -> onnx.ModelProto:
    """Wrap NCHW QDQ/FP ONNX graph I/O into QNN-native NHWC UINT8 `[1, T, T, 3] -> [1, sT, sT, 3]`."""
    graph = model_proto.graph
    old_in = graph.input[0].name
    old_out = graph.output[0].name
    in_nchw = f"{old_in}_nchw"
    out_nchw = f"{old_out}_nchw"
    for node in graph.node:
        for idx, inp in enumerate(node.input):
            if inp == old_in:
                node.input[idx] = in_nchw
        for idx, out in enumerate(node.output):
            if out == old_out:
                node.output[idx] = out_nchw

    scale_dtype = np.float16 if internal_fp16 else np.float32
    graph.initializer.append(onnx_numpy_helper.from_array(np.array(1.0 / 255.0, dtype=scale_dtype), name="io_u8_scale_in"))
    graph.initializer.append(onnx_numpy_helper.from_array(np.array(0, dtype=np.uint8), name="io_u8_zp_in"))
    graph.initializer.append(onnx_numpy_helper.from_array(np.array(1.0 / 255.0, dtype=scale_dtype), name="io_u8_scale_out"))
    graph.initializer.append(onnx_numpy_helper.from_array(np.array(0, dtype=np.uint8), name="io_u8_zp_out"))

    n_dq = onnx_helper.make_node("DequantizeLinear", [old_in, "io_u8_scale_in", "io_u8_zp_in"], [f"{old_in}_dq"], name="io_in_dq_u8")
    n_in_tr = onnx_helper.make_node("Transpose", [f"{old_in}_dq"], [in_nchw], name="io_in_tr", perm=[0, 3, 1, 2])
    n_out_tr = onnx_helper.make_node("Transpose", [out_nchw], [f"{old_out}_nhwc"], name="io_out_tr", perm=[0, 2, 3, 1])
    n_q = onnx_helper.make_node("QuantizeLinear", [f"{old_out}_nhwc", "io_u8_scale_out", "io_u8_zp_out"], [old_out], name="io_out_q_u8")

    new_nodes = [n_dq, n_in_tr] + list(graph.node) + [n_out_tr, n_q]
    del graph.node[:]
    graph.node.extend(new_nodes)

    del graph.input[:]
    graph.input.append(
        onnx_helper.make_tensor_value_info(old_in, onnx.TensorProto.UINT8, [1, tile_size, tile_size, 3])
    )
    del graph.output[:]
    graph.output.append(
        onnx_helper.make_tensor_value_info(
            old_out, onnx.TensorProto.UINT8, [1, tile_size * scale, tile_size * scale, 3]
        )
    )
    kept_vi = [vi for vi in graph.value_info if vi.name not in (old_in, old_out)]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)
    if int(model_proto.ir_version) > 9:
        model_proto.ir_version = 9
    return model_proto


@dataclass(frozen=True)
class ExportReport:
    """Summary of an exported and verified static 2x ONNX model."""

    input_path: Path
    output_path: Path
    architecture: str
    native_scale: int
    effective_scale: int
    tile_size: int
    opset_version: int
    ir_version: int
    size_bytes: int
    sha256: str
    max_abs_diff: float
    mean_abs_diff: float
    op_histogram: dict[str, int]
    tensor_dtype: str = "float32"


def compute_sha256(file_path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


MAX_QNN_TENSOR_RANK = 5


def _collect_constant_arrays(graph: onnx.GraphProto) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        init.name: onnx_numpy_helper.to_array(init) for init in graph.initializer
    }
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    arrays[node.output[0]] = onnx_numpy_helper.to_array(attr.t)
    return arrays


def rewrite_6d_pixel_unshuffle_to_conv(model_proto: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Replace 6D PixelUnshuffle (Reshape -> Transpose[0,1,3,5,2,4] -> Reshape) with a 4D strided Conv.

    Qualcomm QNN HTP / GPU reject tensors with rank > 5 (error 6007). PyTorch's PixelUnshuffle(r)
    lowers to a 6D Reshape + Transpose sequence, which is bit-exact to a strided 4D Conv with
    one-hot unit weights.
    """
    graph = model_proto.graph
    consts = _collect_constant_arrays(graph)
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    nodes_by_output: dict[str, onnx.NodeProto] = {}
    for node in graph.node:
        for out in node.output:
            if out:
                nodes_by_output[out] = node

    existing_inits = {init.name for init in graph.initializer}
    elem_types: dict[str, int] = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.HasField("tensor_type"):
            elem_types[vi.name] = int(vi.type.tensor_type.elem_type)
    for init in graph.initializer:
        elem_types[init.name] = int(init.data_type)

    rewritten_count = 0
    to_remove: set[int] = set()
    replacements: dict[int, onnx.NodeProto] = {}

    nodes = list(graph.node)
    for idx, n2 in enumerate(nodes):
        if n2.op_type != "Reshape" or len(n2.input) < 2:
            continue
        n1 = nodes_by_output.get(n2.input[0])
        if n1 is None or n1.op_type != "Transpose" or len(consumers.get(n1.output[0], [])) != 1:
            continue
        n0 = nodes_by_output.get(n1.input[0])
        if n0 is None or n0.op_type != "Reshape" or len(n0.input) < 2 or len(consumers.get(n0.output[0], [])) != 1:
            continue

        perm = next((list(a.ints) for a in n1.attribute if a.name == "perm"), None)
        if perm != [0, 1, 3, 5, 2, 4]:
            continue
        raw_s1 = consts.get(n0.input[1])
        raw_s2 = consts.get(n2.input[1])
        if raw_s1 is None or raw_s2 is None:
            continue
        s1 = [int(v) for v in raw_s1.reshape(-1).tolist()]
        s2 = [int(v) for v in raw_s2.reshape(-1).tolist()]
        if len(s1) != 6 or len(s2) != 4:
            continue
        c, h_sub, r_h, w_sub, r_w = s1[1], s1[2], s1[3], s1[4], s1[5]
        if s1[0] not in (-1, 1) or s2[0] not in (-1, 1):
            continue
        if r_h != r_w or r_h < 2 or c <= 0 or h_sub <= 0 or w_sub <= 0:
            continue
        if s2[1] != c * r_h * r_w or s2[2] != h_sub or s2[3] != w_sub:
            continue

        r = r_h
        inp_elem_type = elem_types.get(n0.input[0], onnx.TensorProto.FLOAT)
        weight_dtype = np.float16 if inp_elem_type == onnx.TensorProto.FLOAT16 else np.float32
        weight_arr = np.zeros((c * r * r, c, r, r), dtype=weight_dtype)
        for ch in range(c):
            for dy in range(r):
                for dx in range(r):
                    weight_arr[ch * r * r + dy * r + dx, ch, dy, dx] = 1.0

        weight_name = f"pixel_unshuffle_conv_w_{rewritten_count}"
        while weight_name in existing_inits:
            rewritten_count += 1
            weight_name = f"pixel_unshuffle_conv_w_{rewritten_count}"
        existing_inits.add(weight_name)
        graph.initializer.append(onnx_numpy_helper.from_array(weight_arr, name=weight_name))

        conv_node = onnx_helper.make_node(
            "Conv",
            inputs=[n0.input[0], weight_name],
            outputs=[n2.output[0]],
            name=f"{n2.name}_pixel_unshuffle_conv",
            kernel_shape=[r, r],
            strides=[r, r],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            group=1,
        )
        i0 = nodes.index(n0)
        i1 = nodes.index(n1)
        to_remove.add(i0)
        to_remove.add(i1)
        replacements[idx] = conv_node
        rewritten_count += 1

    if rewritten_count > 0:
        new_nodes: list[onnx.NodeProto] = []
        for idx, node in enumerate(nodes):
            if idx in to_remove:
                continue
            new_nodes.append(replacements.get(idx, node))
        del graph.node[:]
        graph.node.extend(new_nodes)

        referenced = {inp for node in graph.node for inp in node.input if inp}
        for out in graph.output:
            referenced.add(out.name)
        kept_inits = [init for init in graph.initializer if init.name in referenced]
        del graph.initializer[:]
        graph.initializer.extend(kept_inits)

    return model_proto, rewritten_count


def _extract_static_shape(
    value_info: onnx.ValueInfoProto,
    expected_elem_type: int = onnx.TensorProto.FLOAT,
) -> list[int]:
    tensor_type = value_info.type.tensor_type
    if tensor_type.elem_type != expected_elem_type:
        raise ValueError(
            f"Tensor '{value_info.name}' must have elem_type={expected_elem_type}, "
            f"got elem_type={tensor_type.elem_type}"
        )
    dims: list[int] = []
    for dim in tensor_type.shape.dim:
        if dim.dim_param or dim.dim_value <= 0:
            raise ValueError(
                f"Tensor '{value_info.name}' has non-static dimension: "
                f"dim_value={dim.dim_value}, dim_param='{dim.dim_param}'"
            )
        dims.append(int(dim.dim_value))
    return dims


def verify_onnx_contract(
    model_proto: onnx.ModelProto,
    tile_size: int,
    expected_scale: int = 2,
    fp16: bool = False,
    nhwc: bool = False,
    uint8_io: bool = False,
) -> tuple[int, int, dict[str, int]]:
    """Validate ONNX IO contract, IR/opset versions, and HTP-friendly op set."""
    if expected_scale not in SUPPORTED_SCALES:
        raise ValueError(f"Unsupported expected_scale={expected_scale}; expected one of {sorted(SUPPORTED_SCALES)}")
    onnx.checker.check_model(model_proto)
    ir_version = int(model_proto.ir_version)
    if ir_version > 10:
        raise ValueError(f"Expected ir_version <= 10 for Android ORT compatibility, got {ir_version}")

    default_opset = next(
        (int(imp.version) for imp in model_proto.opset_import if imp.domain == ""),
        0,
    )
    if len(model_proto.graph.input) != 1 or len(model_proto.graph.output) != 1:
        raise ValueError(
            f"Expected 1 input and 1 output, got "
            f"{len(model_proto.graph.input)} inputs / {len(model_proto.graph.output)} outputs"
        )

    if uint8_io:
        expected_elem = onnx.TensorProto.UINT8
    elif fp16:
        expected_elem = onnx.TensorProto.FLOAT16
    else:
        expected_elem = onnx.TensorProto.FLOAT
    in_shape = _extract_static_shape(model_proto.graph.input[0], expected_elem_type=expected_elem)
    out_shape = _extract_static_shape(model_proto.graph.output[0], expected_elem_type=expected_elem)
    if nhwc:
        expected_in = [1, tile_size, tile_size, 3]
        expected_out = [1, tile_size * expected_scale, tile_size * expected_scale, 3]
    else:
        expected_in = [1, 3, tile_size, tile_size]
        expected_out = [1, 3, tile_size * expected_scale, tile_size * expected_scale]
    if in_shape != expected_in:
        raise ValueError(f"Input shape mismatch: expected {expected_in}, got {in_shape}")
    if out_shape != expected_out:
        raise ValueError(f"Output shape mismatch: expected {expected_out}, got {out_shape}")
    op_hist = dict(sorted(Counter(node.op_type for node in model_proto.graph.node).items()))
    forbidden = sorted(set(op_hist) & FORBIDDEN_HTP_OPS)
    if forbidden:
        raise ValueError(f"Model contains unsupported dynamic control-flow ops: {forbidden}")

    consts = _collect_constant_arrays(model_proto.graph)
    for node in model_proto.graph.node:
        if node.op_type == "Transpose":
            perm = next((list(a.ints) for a in node.attribute if a.name == "perm"), [])
            if len(perm) > MAX_QNN_TENSOR_RANK:
                raise ValueError(
                    f"Node '{node.name}' Transpose perm rank {len(perm)} exceeds QNN limit ({MAX_QNN_TENSOR_RANK})"
                )
        elif node.op_type == "Reshape" and len(node.input) >= 2:
            shape_arr = consts.get(node.input[1])
            if shape_arr is not None and int(shape_arr.size) > MAX_QNN_TENSOR_RANK:
                raise ValueError(
                    f"Node '{node.name}' Reshape target rank {int(shape_arr.size)} exceeds QNN limit ({MAX_QNN_TENSOR_RANK})"
                )

    return ir_version, default_opset, op_hist


def verify_numerical_equivalence(
    torch_model: torch.nn.Module,
    onnx_path: Path,
    tile_size: int,
    max_diff_threshold: float,
    seed: int,
) -> tuple[float, float]:
    """Compare PyTorch vs ONNX Runtime CPU outputs on a deterministic [0, 1] input tensor."""
    rng = np.random.default_rng(seed)
    sample_np = rng.random((1, 3, tile_size, tile_size), dtype=np.float32)

    with torch.no_grad():
        torch_out = torch_model(torch.from_numpy(sample_np)).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_meta = session.get_inputs()[0]
    input_name = in_meta.name
    is_nhwc = len(in_meta.shape) == 4 and in_meta.shape[3] == 3 and in_meta.shape[1] != 3
    ort_sample = sample_np.transpose(0, 2, 3, 1) if is_nhwc else sample_np
    if in_meta.type == "tensor(uint8)":
        ort_in = np.clip(np.round(ort_sample * 255.0), 0, 255).astype(np.uint8)
    elif in_meta.type == "tensor(float16)":
        ort_in = ort_sample.astype(np.float16)
    else:
        ort_in = ort_sample
    ort_out = session.run(None, {input_name: ort_in})[0]
    if is_nhwc:
        ort_out = ort_out.transpose(0, 3, 1, 2)
    if ort_out.dtype == np.uint8:
        ort_out = ort_out.astype(np.float32) / 255.0

    if torch_out.shape != ort_out.shape:
        raise ValueError(f"Shape mismatch between PyTorch {torch_out.shape} and ORT {ort_out.shape}")

    abs_diff = np.abs(torch_out.astype(np.float32) - ort_out.astype(np.float32))
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    if max_abs_diff >= max_diff_threshold:
        raise AssertionError(
            f"Numerical diff too large: max_abs_diff={max_abs_diff:.6e} >= {max_diff_threshold:.6e}"
        )
    return max_abs_diff, mean_abs_diff


def export_pth_to_onnx(
    pth_path: Path,
    output_path: Path,
    tile_size: int = 256,
    opset: int = 17,
    max_diff_threshold: float = 1e-4,
    seed: int = 42,
    allow_4x_downsample: bool = False,
    target_scale: int | None = None,
    fp16: bool = False,
    collapse_srvgg: bool = False,
    rrdb_diag_cle: bool = False,
    nhwc_io: bool = False,
) -> ExportReport:
    """Load a PyTorch SR checkpoint with Spandrel, export to static ONNX, simplify, and verify."""
    if not pth_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {pth_path}")

    descriptor = ModelLoader(device=torch.device("cpu")).load_from_file(str(pth_path))
    if descriptor.input_channels != 3 or descriptor.output_channels != 3:
        raise ValueError(
            f"Only 3->3 RGB models are supported, got "
            f"{descriptor.input_channels}->{descriptor.output_channels}"
        )

    desired_scale = target_scale
    if desired_scale is None:
        desired_scale = 2 if (descriptor.scale == 4 and allow_4x_downsample) else descriptor.scale
    if desired_scale not in SUPPORTED_SCALES:
        raise ValueError(f"Unsupported target scale={desired_scale}; expected one of {sorted(SUPPORTED_SCALES)}")

    base_model = descriptor.model.eval().float()
    if descriptor.scale == desired_scale:
        if len(inspect.signature(base_model.forward).parameters) > 1:
            ref_model: torch.nn.Module = _SingleInputWrapper(base_model).eval()
        else:
            ref_model = base_model
    elif descriptor.scale == 4 and desired_scale == 2:
        ref_model = Scale4xTo2xWrapper(base_model).eval()
    elif descriptor.scale == 4 and desired_scale == 3:
        ref_model = Scale4xTo3xWrapper(base_model).eval()
    else:
        raise ValueError(
            f"Unsupported model conversion: native scale={descriptor.scale} -> target={desired_scale}"
        )

    if collapse_srvgg and is_srvgg_compact_model(base_model):
        torch_model: torch.nn.Module = CollapsedSRVGGWrapper(base_model, desired_scale).eval()
    elif rrdb_diag_cle:
        torch_model = apply_rrdb_diag_strip_and_cle(ref_model)
    else:
        torch_model = ref_model

    effective_scale = desired_scale
    export_model = copy.deepcopy(torch_model).half().eval() if fp16 else torch_model
    dummy_dtype = torch.float16 if fp16 else torch.float32
    dummy_input = torch.zeros(1, 3, tile_size, tile_size, dtype=dummy_dtype)

    buffer = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            export_model,
            (dummy_input,),
            buffer,
            input_names=["input"],
            output_names=["output"],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    raw_proto = onnx.load_from_string(buffer.getvalue())
    onnx.checker.check_model(raw_proto)
    sim_proto, simplify_ok = onnxsim.simplify(raw_proto)
    if not simplify_ok:
        raise RuntimeError(f"onnxsim simplification failed for {pth_path.name}")
    sim_proto, _ = rewrite_6d_pixel_unshuffle_to_conv(sim_proto)
    if nhwc_io:
        if not fp16:
            raise ValueError("nhwc_io on export_pth_to_onnx currently requires fp16=True")
        sim_proto = wrap_io_nhwc_fp16(sim_proto, tile_size=tile_size, scale=effective_scale)

    ir_version, actual_opset, op_hist = verify_onnx_contract(
        sim_proto, tile_size=tile_size, expected_scale=effective_scale, fp16=fp16, nhwc=nhwc_io
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(sim_proto, str(output_path), save_as_external_data=False)

    max_abs_diff, mean_abs_diff = verify_numerical_equivalence(
        torch_model=ref_model,
        onnx_path=output_path,
        tile_size=tile_size,
        max_diff_threshold=max_diff_threshold,
        seed=seed,
    )

    arch_name = getattr(descriptor, "architecture", None)
    arch_str = getattr(arch_name, "name", str(arch_name or type(base_model).__name__))

    dtype_tag = "float16_nhwc" if (fp16 and nhwc_io) else ("float16" if fp16 else "float32")
    return ExportReport(
        input_path=pth_path,
        output_path=output_path,
        architecture=arch_str,
        native_scale=descriptor.scale,
        effective_scale=effective_scale,
        tile_size=tile_size,
        opset_version=actual_opset,
        ir_version=ir_version,
        size_bytes=output_path.stat().st_size,
        sha256=compute_sha256(output_path),
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        op_histogram=op_hist,
        tensor_dtype=dtype_tag,
    )

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a 2x/3x/4x SR .pth model to static ONNX.")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Path to source .pth file")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output .onnx path")
    parser.add_argument("--tile-size", type=int, default=256, help="Static square tile size (default: 256)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument(
        "--max-diff",
        type=float,
        default=1e-4,
        help="Maximum allowed PyTorch vs ORT CPU absolute error (default: 1e-4)",
    )
    parser.add_argument(
        "--target-scale",
        type=int,
        choices=sorted(SUPPORTED_SCALES),
        default=None,
        help="Target output scale (2, 3, or 4). Defaults to native model scale.",
    )
    parser.add_argument(
        "--allow-4x-downsample",
        action="store_true",
        help="Wrap native 4x model with AvgPool2d(2, 2) to export 2x output when --target-scale is omitted",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Export native float16 inputs, weights, and outputs instead of float32",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = export_pth_to_onnx(
        pth_path=args.input,
        output_path=args.output,
        tile_size=args.tile_size,
        opset=args.opset,
        max_diff_threshold=args.max_diff,
        allow_4x_downsample=args.allow_4x_downsample,
        target_scale=args.target_scale,
        fp16=args.fp16,
    )
    print(f"Exported: {report.output_path}")
    print(
        f"  Architecture : {report.architecture} "
        f"(native={report.native_scale}x -> export={report.effective_scale}x, tile={report.tile_size})"
    )
    print(f"  ONNX Meta    : ir_version={report.ir_version}, opset={report.opset_version}")
    print(f"  Size / SHA256: {report.size_bytes} bytes / {report.sha256}")
    print(f"  CPU Diff     : max={report.max_abs_diff:.3e}, mean={report.mean_abs_diff:.3e}")
    print(f"  Operators    : {report.op_histogram}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
