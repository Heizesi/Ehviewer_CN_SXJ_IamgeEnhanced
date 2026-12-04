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

    expected_elem = onnx.TensorProto.FLOAT16 if fp16 else onnx.TensorProto.FLOAT
    in_shape = _extract_static_shape(model_proto.graph.input[0], expected_elem_type=expected_elem)
    out_shape = _extract_static_shape(model_proto.graph.output[0], expected_elem_type=expected_elem)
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
    ort_in = sample_np.astype(np.float16) if in_meta.type == "tensor(float16)" else sample_np
    ort_out = session.run(None, {input_name: ort_in})[0]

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
            torch_model: torch.nn.Module = _SingleInputWrapper(base_model).eval()
        else:
            torch_model = base_model
    elif descriptor.scale == 4 and desired_scale == 2:
        torch_model = Scale4xTo2xWrapper(base_model).eval()
    elif descriptor.scale == 4 and desired_scale == 3:
        torch_model = Scale4xTo3xWrapper(base_model).eval()
    else:
        raise ValueError(
            f"Unsupported model conversion: native scale={descriptor.scale} -> target={desired_scale}"
        )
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

    ir_version, actual_opset, op_hist = verify_onnx_contract(
        sim_proto, tile_size=tile_size, expected_scale=effective_scale, fp16=fp16
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(sim_proto, str(output_path), save_as_external_data=False)

    max_abs_diff, mean_abs_diff = verify_numerical_equivalence(
        torch_model=torch_model,
        onnx_path=output_path,
        tile_size=tile_size,
        max_diff_threshold=max_diff_threshold,
        seed=seed,
    )

    arch_name = getattr(descriptor, "architecture", None)
    arch_str = getattr(arch_name, "name", str(arch_name or type(base_model).__name__))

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
        tensor_dtype="float16" if fp16 else "float32",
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
