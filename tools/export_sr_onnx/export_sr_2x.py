"""Export a 2x super-resolution PyTorch (.pth) model to static-shape ONNX."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import sys
from typing import Sequence

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
from spandrel import ModelLoader
import torch

FORBIDDEN_HTP_OPS = frozenset({"If", "Loop", "Scan", "NonZero"})


class Scale4xTo2xWrapper(torch.nn.Module):
    """Wraps a 4x SR model with an exact 2x2 average-pool downsample to output 2x."""

    def __init__(self, base_model: torch.nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        self.downsample = torch.nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.base_model(x))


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


def compute_sha256(file_path: Path) -> str:
    """Return lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_static_shape(value_info: onnx.ValueInfoProto) -> list[int]:
    tensor_type = value_info.type.tensor_type
    if tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError(
            f"Tensor '{value_info.name}' must be FLOAT(1), got elem_type={tensor_type.elem_type}"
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
) -> tuple[int, int, dict[str, int]]:
    """Validate ONNX IO contract, IR/opset versions, and HTP-friendly op set."""
    onnx.checker.check_model(model_proto)
    ir_version = int(model_proto.ir_version)
    if ir_version > 9:
        raise ValueError(f"Expected ir_version <= 9 for Android ORT compatibility, got {ir_version}")

    default_opset = next(
        (int(imp.version) for imp in model_proto.opset_import if imp.domain == ""),
        0,
    )
    if len(model_proto.graph.input) != 1 or len(model_proto.graph.output) != 1:
        raise ValueError(
            f"Expected 1 input and 1 output, got "
            f"{len(model_proto.graph.input)} inputs / {len(model_proto.graph.output)} outputs"
        )

    in_shape = _extract_static_shape(model_proto.graph.input[0])
    out_shape = _extract_static_shape(model_proto.graph.output[0])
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
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: sample_np})[0]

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
) -> ExportReport:
    """Load a PyTorch SR checkpoint with Spandrel, export to static 2x ONNX, simplify, and verify."""
    if not pth_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {pth_path}")

    descriptor = ModelLoader(device=torch.device("cpu")).load_from_file(str(pth_path))
    if descriptor.input_channels != 3 or descriptor.output_channels != 3:
        raise ValueError(
            f"Only 3->3 RGB models are supported, got "
            f"{descriptor.input_channels}->{descriptor.output_channels}"
        )

    base_model = descriptor.model.eval().float()
    if descriptor.scale == 2:
        torch_model: torch.nn.Module = base_model
    elif descriptor.scale == 4 and allow_4x_downsample:
        torch_model = Scale4xTo2xWrapper(base_model).eval()
    else:
        raise ValueError(
            f"Unsupported model scale={descriptor.scale} (allow_4x_downsample={allow_4x_downsample})"
        )

    dummy_input = torch.zeros(1, 3, tile_size, tile_size, dtype=torch.float32)

    buffer = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            torch_model,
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

    ir_version, actual_opset, op_hist = verify_onnx_contract(
        sim_proto, tile_size=tile_size, expected_scale=2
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
        effective_scale=2,
        tile_size=tile_size,
        opset_version=actual_opset,
        ir_version=ir_version,
        size_bytes=output_path.stat().st_size,
        sha256=compute_sha256(output_path),
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        op_histogram=op_hist,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a 2x SR .pth model to static ONNX.")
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
        "--allow-4x-downsample",
        action="store_true",
        help="Wrap native 4x model with AvgPool2d(2, 2) to export 2x output",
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
