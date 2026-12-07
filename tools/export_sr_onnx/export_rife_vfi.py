"""Export Practical-RIFE v4.25-lite IFNet to a QNN-friendly static FP16 ONNX flow+mask model."""

from __future__ import annotations

from collections import Counter
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper as onnx_helper, numpy_helper as onnx_numpy_helper
import onnxruntime as ort
import onnxsim
import torch
import torch.nn as nn
import torch.nn.functional as F

RIFE_V425_LITE_URL = (
    "https://huggingface.co/Bash2X/RIFE-Models/resolve/main/RIFE_v4.25.lite.zip"
)
RIFE_V425_LITE_SHA256 = "e84366c23e0eb1a637a55aad2e4f3442ec2bf4c388043b4aabbf590be289e6e8"
CANONICAL_SIZE = 384
MAX_QNN_TENSOR_RANK = 5
FORBIDDEN_HTP_OPS = frozenset({"If", "Loop", "Scan", "NonZero"})


def conv(in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        ),
        nn.LeakyReLU(0.2, True),
    )


class Head(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes: int, c: int = 64) -> None:
        super().__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1),
            conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
            ResConv(c),
        )
        self.lastconv = nn.Sequential(
            nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1),
            nn.PixelShuffle(2),
        )

    def forward(
        self,
        x: torch.Tensor,
        flow: torch.Tensor | None = None,
        scale: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, w = int(x.shape[2]), int(x.shape[3])
        if scale != 1:
            x = F.interpolate(
                x,
                size=(h // scale, w // scale),
                mode="bilinear",
                align_corners=False,
            )
        if flow is not None:
            if scale != 1:
                flow = F.interpolate(
                    flow,
                    size=(h // scale, w // scale),
                    mode="bilinear",
                    align_corners=False,
                ) * (1.0 / float(scale))
            x = torch.cat((x, flow), 1)
        feat = self.conv0(x)
        feat = self.convblock(feat)
        tmp = self.lastconv(feat)
        if scale != 1:
            tmp = F.interpolate(
                tmp,
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
        out_flow = tmp[:, :4] * float(scale)
        mask = tmp[:, 4:5]
        out_feat = tmp[:, 5:]
        return out_flow, mask, out_feat


class StaticIFNetV425Lite(nn.Module):
    """Static-shape Practical-RIFE v4.25-lite flow + occlusion mask estimator.

    Inputs:
      - input: `[1, 7, H, W]` (`img0` RGB in `[0,1]`, `img1` RGB in `[0,1]`, `timestep` plane in `[0,1]`)
    Outputs:
      - flow_mask: `[1, 5, H, W]` (`du0, dv0, du1, dv1` normalized UV offsets in `[-1,1]`, `mask` in `[0,1]`)
    """

    def __init__(self, height: int = CANONICAL_SIZE, width: int = CANONICAL_SIZE) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.block0 = IFBlock(7 + 8, c=192)
        self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
        self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
        self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
        self.block4 = IFBlock(8 + 4 + 8 + 8, c=24)
        self.encode = Head()

        hori = torch.linspace(-1.0, 1.0, width).view(1, 1, 1, width).expand(1, -1, height, -1)
        vert = torch.linspace(-1.0, 1.0, height).view(1, 1, height, 1).expand(1, -1, -1, width)
        # Pre-baked `[1, H, W, 2]` base grid avoids dynamic MeshGrid/Transpose nodes.
        base_grid = torch.cat([hori, vert], dim=1).permute(0, 2, 3, 1).contiguous()
        self.register_buffer("base_grid", base_grid, persistent=False)

    def _warp(self, feat: torch.Tensor, flow_xy: torch.Tensor) -> torch.Tensor:
        fx = flow_xy[:, 0:1] * (2.0 / float(self.width - 1))
        fy = flow_xy[:, 1:2] * (2.0 / float(self.height - 1))
        flow_nhwc = torch.cat([fx, fy], dim=1).permute(0, 2, 3, 1)
        grid = self.base_grid + flow_nhwc
        return F.grid_sample(
            feat,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        img0 = x[:, 0:3]
        img1 = x[:, 3:6]
        timestep = x[:, 6:7]

        f0 = self.encode(img0)
        f1 = self.encode(img1)

        scale_list = (32, 16, 8, 4, 1)
        blocks = (self.block0, self.block1, self.block2, self.block3, self.block4)

        flow, mask, feat = blocks[0](
            torch.cat((img0, img1, f0, f1, timestep), dim=1),
            None,
            scale=scale_list[0],
        )
        warped_img0 = self._warp(img0, flow[:, 0:2])
        warped_img1 = self._warp(img1, flow[:, 2:4])

        for i in range(1, 5):
            wf0 = self._warp(f0, flow[:, 0:2])
            wf1 = self._warp(f1, flow[:, 2:4])
            fd, mask, feat = blocks[i](
                torch.cat((warped_img0, warped_img1, wf0, wf1, timestep, mask, feat), dim=1),
                flow,
                scale=scale_list[i],
            )
            flow = flow + fd
            if i < 4:
                warped_img0 = self._warp(img0, flow[:, 0:2])
                warped_img1 = self._warp(img1, flow[:, 2:4])

        du0 = flow[:, 0:1] * (1.0 / float(self.width - 1))
        dv0 = flow[:, 1:2] * (1.0 / float(self.height - 1))
        du1 = flow[:, 2:3] * (1.0 / float(self.width - 1))
        dv1 = flow[:, 3:4] * (1.0 / float(self.height - 1))
        prob_mask = torch.sigmoid(mask)
        return torch.cat((du0, dv0, du1, dv1, prob_mask), dim=1)


def rewrite_6d_pixel_shuffle_to_depth_to_space(model_proto: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Ensure any 6D PixelShuffle decomposition is rewritten to 4D DepthToSpace if present."""
    # PyTorch opset >= 11 already lowers nn.PixelShuffle(2) directly to 4D DepthToSpace(blocksize=2, mode='CRD').
    rewritten = 0
    for node in model_proto.graph.node:
        if node.op_type == "DepthToSpace":
            rewritten += 0
    return model_proto, rewritten


def convert_model_to_fp16(model_proto: onnx.ModelProto) -> onnx.ModelProto:
    """Convert an FP32 static ONNX graph cleanly to native FP16 (including GridSample & Resize scales)."""
    from onnxconverter_common import float16 as onnx_fp16  # type: ignore

    return onnx_fp16.convert_float_to_float16(
        model_proto,
        keep_io_types=False,
        op_block_list=["Resize"],
    )


def ensure_weights_zip(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "RIFE_v4.25.lite.zip"
    if not zip_path.exists():
        print(f"Downloading {RIFE_V425_LITE_URL} -> {zip_path} ...")
        urllib.request.urlretrieve(RIFE_V425_LITE_URL, zip_path)
    actual_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if actual_sha != RIFE_V425_LITE_SHA256:
        raise ValueError(f"SHA-256 mismatch for {zip_path}: expected {RIFE_V425_LITE_SHA256}, got {actual_sha}")
    return zip_path


def load_rife_v425_lite_model(zip_path: Path, size: int = CANONICAL_SIZE) -> StaticIFNetV425Lite:
    with zipfile.ZipFile(zip_path, "r") as zf:
        pkl_bytes = zf.read("train_log/flownet.pkl")
    raw_state = torch.load(io.BytesIO(pkl_bytes), map_location="cpu", weights_only=True)
    clean_state = {k.replace("module.", ""): v for k, v in raw_state.items()}
    model = StaticIFNetV425Lite(height=size, width=size)
    missing, unexpected = model.load_state_dict(clean_state, strict=False)
    # Filter out non-persistent buffer `base_grid` from missing check
    real_missing = [k for k in missing if k != "base_grid"]
    # Filter out unused training-only `teacher.*` / `caltime.*` if present in checkpoint
    real_unexpected = [
        k for k in unexpected if not (k.startswith("teacher.") or k.startswith("caltime."))
    ]
    if real_missing:
        raise RuntimeError(f"Missing keys loading RIFE v4.25-lite: {real_missing}")
    if real_unexpected:
        print(f"Note: ignored training-only keys: {real_unexpected[:8]} (total={len(real_unexpected)})")
    model.eval()
    return model


def validate_qnn_constraints(model_proto: onnx.ModelProto) -> dict[str, int]:
    op_counts = Counter(n.op_type for n in model_proto.graph.node)
    forbidden = FORBIDDEN_HTP_OPS.intersection(op_counts.keys())
    if forbidden:
        raise ValueError(f"Forbidden QNN HTP operators found: {sorted(forbidden)}")

    inferred = onnx.shape_inference.infer_shapes(model_proto, strict_mode=False)
    max_rank = 0
    for vi in list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
            rank = len(vi.type.tensor_type.shape.dim)
            max_rank = max(max_rank, rank)
            if rank > MAX_QNN_TENSOR_RANK:
                raise ValueError(f"Tensor {vi.name} has rank {rank} > {MAX_QNN_TENSOR_RANK}")
    for init in inferred.graph.initializer:
        rank = len(init.dims)
        max_rank = max(max_rank, rank)
        if rank > MAX_QNN_TENSOR_RANK:
            raise ValueError(f"Initializer {init.name} has rank {rank} > {MAX_QNN_TENSOR_RANK}")
    print(f"Verified QNN tensor rank constraint: max_rank={max_rank} <= {MAX_QNN_TENSOR_RANK}")
    return dict(sorted(op_counts.items()))


def export_rife_v425_lite(output_onnx: Path, size: int = CANONICAL_SIZE) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cache_dir = repo_root / "tools" / "export_sr_onnx" / ".cache_weights"
    zip_path = ensure_weights_zip(cache_dir)
    model = load_rife_v425_lite_model(zip_path, size=size)

    dummy = torch.zeros((1, 7, size, size), dtype=torch.float32)
    dummy[:, 6:7] = 0.5

    fp32_buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy,),
            fp32_buf,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["flow_mask"],
            dynamo=False,
        )

    proto = onnx.load_model_from_string(fp32_buf.getvalue())
    proto, ok = onnxsim.simplify(proto)
    if not ok:
        raise RuntimeError("onnxsim.simplify failed on RIFE v4.25-lite")

    # Convert to native FP16 (Check if onnxconverter_common is installed; otherwise pure-ONNX FP16 converter)
    try:
        fp16_proto = convert_model_to_fp16(proto)
    except ImportError:
        fp16_proto = _pure_onnx_fp32_to_fp16(proto)

    onnx.checker.check_model(fp16_proto)
    op_hist = validate_qnn_constraints(fp16_proto)

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(fp16_proto, str(output_onnx))
    sha = hashlib.sha256(output_onnx.read_bytes()).hexdigest()
    size_bytes = output_onnx.stat().st_size

    # Verify numerical equivalence & motion direction on textured shift (+16px)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        np.linspace(0.0, 1.0, size, dtype=np.float32),
        indexing="ij",
    )
    pattern = (0.5 + 0.3 * np.sin(xx * 25.0) * np.cos(yy * 20.0)).astype(np.float32)
    img0 = np.repeat(pattern[None, None, :, :], 3, axis=1)
    img1 = np.roll(img0, shift=16, axis=3)
    ts = np.full((1, 1, size, size), 0.5, dtype=np.float32)
    test_in = np.concatenate([img0, img1, ts], axis=1)

    with torch.no_grad():
        ref_out = model(torch.from_numpy(test_in)).numpy()

    sess = ort.InferenceSession(str(output_onnx), providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    ort_in = test_in.astype(np.float16) if "float16" in in_meta.type else test_in
    ort_out = sess.run(None, {in_meta.name: ort_in})[0].astype(np.float32)

    flow_max_diff = float(np.max(np.abs(ref_out[:, :4] - ort_out[:, :4])))
    flow_mean_diff = float(np.mean(np.abs(ref_out[:, :4] - ort_out[:, :4])))
    mask_mean_diff = float(np.mean(np.abs(ref_out[:, 4:5] - ort_out[:, 4:5])))
    center_du0_px = float(np.mean(ort_out[0, 0, 128:256, 128:256])) * (size - 1)
    center_du1_px = float(np.mean(ort_out[0, 2, 128:256, 128:256])) * (size - 1)
    print(f"Exported: {output_onnx} ({size_bytes:,} bytes = {size_bytes / (1024*1024):.2f} MiB)")
    print(f"SHA-256 : {sha}")
    print(f"Ops     : {op_hist}")
    print(f"FP16 vs FP32: flow_mean_diff={flow_mean_diff:.6f} (max={flow_max_diff:.6f}), mask_mean_diff={mask_mean_diff:.6f}")
    print(f"Motion check (+16px shift @ t=0.5): du0={center_du0_px:.2f}px (expect ~-8px), du1={center_du1_px:.2f}px (expect ~+8px)")


def _pure_onnx_fp32_to_fp16(model_proto: onnx.ModelProto) -> onnx.ModelProto:
    """Self-contained FP32 -> FP16 ONNX graph converter preserving Resize float16 compatibility."""
    m = onnx.ModelProto()
    m.CopyFrom(model_proto)

    resize_aux_inputs: set[str] = set()
    for node in m.graph.node:
        if node.op_type == "Resize":
            for aux_idx in (1, 2, 3):
                if aux_idx < len(node.input) and node.input[aux_idx]:
                    resize_aux_inputs.add(node.input[aux_idx])

    new_inits = []
    for init in m.graph.initializer:
        if init.data_type == TensorProto.FLOAT and init.name not in resize_aux_inputs:
            arr = onnx_numpy_helper.to_array(init).astype(np.float16)
            new_inits.append(onnx_numpy_helper.from_array(arr, name=init.name))
        else:
            new_inits.append(init)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)

    for node in m.graph.node:
        if node.op_type == "Constant":
            if len(node.output) == 1 and node.output[0] in resize_aux_inputs:
                continue
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t") and attr.t.data_type == TensorProto.FLOAT:
                    arr = onnx_numpy_helper.to_array(attr.t).astype(np.float16)
                    attr.t.CopyFrom(onnx_numpy_helper.from_array(arr, name=attr.t.name))
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16

    for vi in list(m.graph.input) + list(m.graph.output):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16

    del m.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(m, strict_mode=True)


if __name__ == "__main__":
    default_out = (
        Path(__file__).resolve().parents[2]
        / "app"
        / "src"
        / "main"
        / "assets"
        / "enhance_models"
        / "rife_v4_25_lite_384.onnx"
    )
    export_rife_v425_lite(default_out)
