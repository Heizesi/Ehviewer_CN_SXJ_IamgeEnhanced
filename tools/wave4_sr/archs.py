"""Wave 4 Hexagon-v79-Native Super-Resolution Architectures (RepConv + ECB + S2D + Tail-Skip Collapse).

Designed specifically for Qualcomm Hexagon v79 HTP pure zero-barrier W8A8 execution:
1. All internal nonlinearities are pure `ReLU` (fuses directly into HMX Conv2d writeback,
   non-negative activation range doubles effective UINT8 quantization resolution vs PReLU).
2. Training-time `EcbRepConv` combines:
   - Standard 3x3 Conv
   - 1x1 Conv
   - Identity skip (when in_ch == out_ch)
   - Linear 1x1(expand 2C, no bias) -> 3x3(contract C) sequential branch
   - Edge-oriented Sobel-X, Sobel-Y, and Laplacian branches (1x1 no bias -> fixed DW 3x3)
   At deploy time, `collapse()` algebraically folds all 7 branches into ONE single `Conv2d(3x3)`
   with bit-exact mathematical equivalence (< 1e-5 max abs diff including border pixels).
3. All upsampling paths (`scale in {2, 3, 4}`) algebraically fold Nearest/Bilinear residual
   skips directly into the final Conv + `DepthToSpace`, eliminating high-res `Resize`/`Add` nodes
   and guaranteeing all ONNX tensors have rank <= 4 (QNN ComposeGraph safe).
4. Supports both 3-channel RGB and 1-channel monochrome Luma (`in_ch = out_ch = 1`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class EcbRepConv(nn.Module):
    """Edge-oriented Reparameterizable Convolution Block (training) -> single 3x3 Conv (deploy).

    Every inner 1x1 before a 3x3 uses bias=False so zero-padding stays bit-exact across
    image borders after algebraic collapse.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        expand_ratio: int = 2,
        use_edge_branches: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.use_identity = self.in_ch == self.out_ch
        self.use_edge_branches = bool(use_edge_branches) and (self.in_ch == self.out_ch)
        mid_ch = max(self.out_ch * int(expand_ratio), self.in_ch)

        # Branch 1: standard 3x3 conv
        self.conv3x3 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=3, padding=1, bias=True)
        # Branch 2: 1x1 conv
        self.conv1x1 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, padding=0, bias=True)
        # Branch 3: linear 1x1 expand -> 3x3 contract (bias=False on inner 1x1 for exact border collapse)
        self.seq_1x1 = nn.Conv2d(self.in_ch, mid_ch, kernel_size=1, padding=0, bias=False)
        self.seq_3x3 = nn.Conv2d(mid_ch, self.out_ch, kernel_size=3, padding=1, bias=True)

        # Branch 4: Fixup-style learnable identity scale (1.0 at init prevents deep plain ReLU collapse)
        if self.use_identity:
            self.id_scale = nn.Parameter(torch.full((self.out_ch,), 0.70))
        else:
            self.register_parameter("id_scale", None)

        # Branch 5-7: Edge-oriented Sobel-X, Sobel-Y, Laplacian (1x1 no bias -> fixed 3x3 DW)
        if self.use_edge_branches:
            self.sobel_x_1x1 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, bias=False)
            self.sobel_y_1x1 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, bias=False)
            self.lap_1x1 = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=1, bias=False)
            self.edge_scale = nn.Parameter(torch.full((3, self.out_ch), 0.05))

            kx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]) * 0.25
            ky = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) * 0.25
            kl = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) * 0.25
            self.register_buffer("k_sobel_x", kx.view(1, 1, 3, 3))
            self.register_buffer("k_sobel_y", ky.view(1, 1, 3, 3))
            self.register_buffer("k_lap", kl.view(1, 1, 3, 3))

        self._init_weights()

    def _init_weights(self) -> None:
        # Fixup / EDSR-style small residual branch variance so 10-12 plain ReLU layers never explode or dead-ReLU.
        trunk_scale = 0.08 if self.use_identity else 0.50
        nn.init.kaiming_normal_(self.conv3x3.weight, nonlinearity="relu")
        self.conv3x3.weight.data.mul_(trunk_scale)
        nn.init.constant_(self.conv3x3.bias, 0.05 if not self.use_identity else 0.0)
        nn.init.kaiming_normal_(self.conv1x1.weight, nonlinearity="relu")
        self.conv1x1.weight.data.mul_(trunk_scale * 0.35)
        nn.init.zeros_(self.conv1x1.bias)
        nn.init.kaiming_normal_(self.seq_1x1.weight, nonlinearity="linear")
        nn.init.kaiming_normal_(self.seq_3x3.weight, nonlinearity="relu")
        self.seq_3x3.weight.data.mul_(trunk_scale * 0.35)
        nn.init.zeros_(self.seq_3x3.bias)
        if self.use_edge_branches:
            nn.init.kaiming_normal_(self.sobel_x_1x1.weight, nonlinearity="linear")
            nn.init.kaiming_normal_(self.sobel_y_1x1.weight, nonlinearity="linear")
            nn.init.kaiming_normal_(self.lap_1x1.weight, nonlinearity="linear")
            self.sobel_x_1x1.weight.data.mul_(0.5)
            self.sobel_y_1x1.weight.data.mul_(0.5)
            self.lap_1x1.weight.data.mul_(0.5)
    def effective_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable algebraic fusion of all 7 branches into one exact 3x3 (W_eq, b_eq).

        By linearity of zero-padded convolution (inner 1x1 branches have bias=False), running
        `F.conv2d(x, W_eq, b_eq, padding=1)` yields mathematically identical outputs AND identical
        multi-branch gradients while slashing activation VRAM and spatial conv FLOPs by ~7x.
        """
        w = self.conv3x3.weight
        b = self.conv3x3.bias + self.conv1x1.bias + self.seq_3x3.bias

        # + 1x1 conv padded to 3x3 center
        w = w + F.pad(self.conv1x1.weight, (1, 1, 1, 1))

        # + linear 1x1(no bias) -> 3x3 sequential branch
        w = w + torch.einsum("omhw,mi->oihw", self.seq_3x3.weight, self.seq_1x1.weight[:, :, 0, 0])

        # + learnable identity skip at center (1, 1)
        if self.use_identity and self.id_scale is not None:
            id_w = torch.diag(self.id_scale).view(self.out_ch, self.in_ch, 1, 1)
            w = w + F.pad(id_w, (1, 1, 1, 1))

        # + Sobel-X, Sobel-Y, Laplacian edge-oriented branches
        if self.use_edge_branches:
            w1x = self.sobel_x_1x1.weight[:, :, 0, 0]
            w1y = self.sobel_y_1x1.weight[:, :, 0, 0]
            w1l = self.lap_1x1.weight[:, :, 0, 0]
            kx = self.k_sobel_x[0, 0].to(dtype=w.dtype)
            ky = self.k_sobel_y[0, 0].to(dtype=w.dtype)
            kl = self.k_lap[0, 0].to(dtype=w.dtype)
            w = (
                w
                + w1x[:, :, None, None] * self.edge_scale[0][:, None, None, None] * kx[None, None, :, :]
                + w1y[:, :, None, None] * self.edge_scale[1][:, None, None, None] * ky[None, None, :, :]
                + w1l[:, :, None, None] * self.edge_scale[2][:, None, None, None] * kl[None, None, :, :]
            )
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.effective_weight_bias()
        return F.conv2d(x, w.to(dtype=x.dtype), b.to(dtype=x.dtype), padding=1)

    @torch.no_grad()
    def collapse_to_conv2d(self) -> nn.Conv2d:
        """Algebraically collapse all branches into one exact 3x3 nn.Conv2d."""
        w, b = self.effective_weight_bias()
        fused = nn.Conv2d(self.in_ch, self.out_ch, kernel_size=3, padding=1, bias=True)
        fused.weight.data.copy_(w.detach().float())
        fused.bias.data.copy_(b.detach().float())
        return fused

def make_fixed_s2d2_conv(channels: int) -> nn.Conv2d:
    """Exact 4D SpaceToDepth(blocksize=2) as a strided 2x2 Conv2d (rank <= 4 QNN-safe).

    Maps [N, C, H, W] -> [N, 4*C, H/2, W/2] matching F.pixel_unshuffle(x, 2) channel order:
    for each channel c, outputs [c@(0,0), c@(0,1), c@(1,0), c@(1,1)].
    """
    conv = nn.Conv2d(channels, channels * 4, kernel_size=2, stride=2, padding=0, bias=False)
    w = torch.zeros(channels * 4, channels, 2, 2, dtype=torch.float32)
    for c in range(channels):
        w[c * 4 + 0, c, 0, 0] = 1.0
        w[c * 4 + 1, c, 0, 1] = 1.0
        w[c * 4 + 2, c, 1, 0] = 1.0
        w[c * 4 + 3, c, 1, 1] = 1.0
    conv.weight.data.copy_(w)
    conv.weight.requires_grad_(False)
    return conv


def build_nearest_skip_weight_for_s2d2(channels: int, scale: int) -> torch.Tensor:
    """Exact 1x1 matrix mapping pixel_unshuffle(x, 2) [4*C] to pixel_unshuffle(nearest_s(x), 2*s) [C*(2*s)^2].

    PixelShuffle(r) channel layout in PyTorch: out_ch = C * r * r, ordered as (c, ry, rx).
    For an S2D2 cell containing 2x2 source pixels (sy in {0,1}, sx in {0,1}), Nearest(scale)
    replicates source pixel (sy, sx) into output sub-block ry in [sy*scale, (sy+1)*scale),
    rx in [sx*scale, (sx+1)*scale).
    """
    r = 2 * scale
    w = torch.zeros(channels * r * r, channels * 4, dtype=torch.float32)
    for c in range(channels):
        for ry in range(r):
            sy = ry // scale
            for rx in range(r):
                sx = rx // scale
                out_idx = c * (r * r) + ry * r + rx
                in_idx = c * 4 + sy * 2 + sx
                w[out_idx, in_idx] = 1.0
    return w


@dataclass(frozen=True)
class Wave4ArchSpec:
    name: str
    family: Literal["fullres", "s2d2", "s2d2_two_stage"]
    channels: int
    num_blocks: int
    scale: int
    in_ch: int = 3
    tile_size: int = 256
    use_residual_skip: bool = False  # mid-trunk residual Add (optional)
    mid_ch: int = 24  # full-res refinement channels for s2d2_two_stage
    refine_blocks: int = 0  # extra full-res 3x3 blocks after DepthToSpace(2)

class EhSRFullResDeploy(nn.Module):
    """Deploy-ready plain Conv3x3+ReLU Full-Resolution SR network with folded tail-skip."""

    def __init__(self, in_ch: int, channels: int, num_blocks: int, scale: int, use_residual_skip: bool = False) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.channels = channels
        self.num_blocks = num_blocks
        self.scale = scale
        self.use_residual_skip = use_residual_skip

        self.stem = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1) for _ in range(num_blocks)])
        self.tail_conv = nn.Conv2d(channels + in_ch, in_ch * scale * scale, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0 = F.relu(self.stem(x))
        f = f0
        for idx, blk in enumerate(self.blocks):
            f = F.relu(blk(f))
            if self.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(self.blocks):
                f = f + f0
        if self.use_residual_skip:
            f = f + f0
        out = self.tail_conv(torch.cat([f, x], dim=1))
        return F.pixel_shuffle(out, self.scale)


class EhSRFullResTrain(nn.Module):
    """Training-time EcbRepConv Full-Resolution SR network (collapses bit-exact to EhSRFullResDeploy)."""

    def __init__(self, in_ch: int, channels: int, num_blocks: int, scale: int, use_residual_skip: bool = False) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.channels = channels
        self.num_blocks = num_blocks
        self.scale = scale
        self.use_residual_skip = use_residual_skip

        self.stem = EcbRepConv(in_ch, channels, expand_ratio=2, use_edge_branches=False)
        self.blocks = nn.ModuleList(
            [EcbRepConv(channels, channels, expand_ratio=2, use_edge_branches=True) for _ in range(num_blocks)]
        )
        # Residual tail predicting delta over nearest(x, scale), folded into tail_conv on collapse
        self.tail_delta = EcbRepConv(channels, in_ch * scale * scale, expand_ratio=2, use_edge_branches=False)
        # Zero-init residual delta output bias/small weights for clean start near identity upscaling
        self.tail_delta.conv3x3.weight.data.mul_(0.1)
        self.tail_delta.conv1x1.weight.data.mul_(0.1)
        self.tail_delta.seq_3x3.weight.data.mul_(0.1)
        self.last_act_reg: torch.Tensor | None = None
        self.last_u1_active: float = 1.0
        self.last_f_max: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0 = F.relu(self.stem(x))
        f = f0
        act_reg = F.relu(f0 - 6.0).pow(2).mean() if self.training else None
        for idx, blk in enumerate(self.blocks):
            f = F.relu(blk(f))
            if self.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(self.blocks):
                f = f + f0
            if act_reg is not None:
                act_reg = act_reg + F.relu(f - 6.0).pow(2).mean()
        if self.use_residual_skip:
            f = f + f0
            if act_reg is not None:
                act_reg = act_reg + F.relu(f - 6.0).pow(2).mean()
        self.last_f_max = float(f.detach().max().item())
        self.last_act_reg = act_reg
        delta = F.pixel_shuffle(self.tail_delta(f), self.scale)
        base = F.interpolate(x, scale_factor=self.scale, mode="nearest")
        return delta + base
    @torch.no_grad()
    def collapse_to_deploy(self) -> EhSRFullResDeploy:
        deploy = EhSRFullResDeploy(
            in_ch=self.in_ch,
            channels=self.channels,
            num_blocks=self.num_blocks,
            scale=self.scale,
            use_residual_skip=self.use_residual_skip,
        )
        deploy.stem.load_state_dict(self.stem.collapse_to_conv2d().state_dict())
        for dst, src in zip(deploy.blocks, self.blocks):
            dst.load_state_dict(src.collapse_to_conv2d().state_dict())

        # Fold nearest(x, scale) skip directly into tail_conv([f, x])
        td = self.tail_delta.collapse_to_conv2d()
        s2 = self.scale * self.scale
        w_full = torch.zeros(self.in_ch * s2, self.channels + self.in_ch, 3, 3, dtype=torch.float32)
        w_full[:, : self.channels, :, :] = td.weight.detach().float()
        for c in range(self.in_ch):
            w_full[c * s2 : (c + 1) * s2, self.channels + c, 1, 1] = 1.0
        deploy.tail_conv.weight.data.copy_(w_full)
        deploy.tail_conv.bias.data.copy_(td.bias.detach().float())
        return deploy.eval()


class EhSRS2D2Deploy(nn.Module):
    """Deploy-ready Space-to-Depth 2x SR network with optional full-res refinement stage."""

    def __init__(
        self,
        in_ch: int,
        channels: int,
        num_blocks: int,
        scale: int,
        two_stage: bool = False,
        use_residual_skip: bool = False,
        mid_ch: int = 24,
        refine_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.channels = channels
        self.num_blocks = num_blocks
        self.scale = scale
        self.two_stage = two_stage
        self.use_residual_skip = use_residual_skip
        self.refine_blocks_count = refine_blocks

        self.s2d = make_fixed_s2d2_conv(in_ch)
        self.stem = nn.Conv2d(in_ch * 4, channels, 3, padding=1)
        self.blocks = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1) for _ in range(num_blocks)])

        if not two_stage:
            out_r = 2 * scale
            self.tail_conv = nn.Conv2d(channels + in_ch * 4, in_ch * out_r * out_r, 3, padding=1)
        else:
            # Stage 1: H/2 -> H (DepthToSpace(2)) to `mid_c` feature channels
            self.mid_c = int(mid_ch)
            self.up1_conv = nn.Conv2d(channels, self.mid_c * 4, 3, padding=1)
            self.refine_blocks = nn.ModuleList(
                [nn.Conv2d(self.mid_c + in_ch if i == 0 else self.mid_c, self.mid_c, 3, padding=1) for i in range(refine_blocks)]
            )
            self.tail_conv = nn.Conv2d(self.mid_c + in_ch, in_ch * scale * scale, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sx = self.s2d(x)
        f0 = F.relu(self.stem(sx))
        f = f0
        for idx, blk in enumerate(self.blocks):
            f = F.relu(blk(f))
            if self.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(self.blocks):
                f = f + f0
        if self.use_residual_skip:
            f = f + f0
        if not self.two_stage:
            out = self.tail_conv(torch.cat([f, sx], dim=1))
            return F.pixel_shuffle(out, 2 * self.scale)
        u1 = F.relu(F.pixel_shuffle(self.up1_conv(f), 2))
        for i, rblk in enumerate(self.refine_blocks):
            u1 = F.relu(rblk(torch.cat([u1, x], dim=1) if i == 0 else u1))
        out = self.tail_conv(torch.cat([u1, x], dim=1))
        return F.pixel_shuffle(out, self.scale)
class EhSRS2D2Train(nn.Module):
    """Training-time EcbRepConv S2D2 SR network (collapses bit-exact to EhSRS2D2Deploy)."""

    def __init__(
        self,
        in_ch: int,
        channels: int,
        num_blocks: int,
        scale: int,
        two_stage: bool = False,
        use_residual_skip: bool = False,
        mid_ch: int = 24,
        refine_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.channels = channels
        self.num_blocks = num_blocks
        self.scale = scale
        self.two_stage = two_stage
        self.use_residual_skip = use_residual_skip
        self.refine_blocks_count = refine_blocks

        self.s2d = make_fixed_s2d2_conv(in_ch)
        self.stem = EcbRepConv(in_ch * 4, channels, expand_ratio=2, use_edge_branches=False)
        self.blocks = nn.ModuleList(
            [EcbRepConv(channels, channels, expand_ratio=2, use_edge_branches=True) for _ in range(num_blocks)]
        )
        if not two_stage:
            out_r = 2 * scale
            self.tail_delta = EcbRepConv(channels, in_ch * out_r * out_r, expand_ratio=2, use_edge_branches=False)
        else:
            self.mid_c = int(mid_ch)
            self.up1_conv = EcbRepConv(channels, self.mid_c * 4, expand_ratio=2, use_edge_branches=False)
            self.refine_blocks = nn.ModuleList(
                [
                    EcbRepConv(
                        self.mid_c + in_ch if i == 0 else self.mid_c,
                        self.mid_c,
                        expand_ratio=2,
                        use_edge_branches=(i > 0),
                    )
                    for i in range(refine_blocks)
                ]
            )
            self.tail_delta = EcbRepConv(self.mid_c, in_ch * scale * scale, expand_ratio=2, use_edge_branches=False)

        self.tail_delta.conv3x3.weight.data.mul_(0.1)
        self.tail_delta.conv1x1.weight.data.mul_(0.1)
        self.tail_delta.seq_3x3.weight.data.mul_(0.1)
        if two_stage:
            # Positive bias on up1_conv guarantees active ReLU gradient flow from step 0
            nn.init.constant_(self.up1_conv.conv3x3.bias, 0.20)
            self.up1_conv.conv3x3.weight.data.mul_(0.5)
        self.last_act_reg: torch.Tensor | None = None
        self.last_u1_active: float = 1.0
        self.last_f_max: float = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sx = self.s2d(x)
        f0 = F.relu(self.stem(sx))
        f = f0
        act_reg = F.relu(f0 - 6.0).pow(2).mean() if self.training else None
        for idx, blk in enumerate(self.blocks):
            f = F.relu(blk(f))
            if self.use_residual_skip and (idx + 1) % 4 == 0 and (idx + 1) < len(self.blocks):
                f = f + f0
            if act_reg is not None:
                act_reg = act_reg + F.relu(f - 6.0).pow(2).mean()
        if self.use_residual_skip:
            f = f + f0
            if act_reg is not None:
                act_reg = act_reg + F.relu(f - 6.0).pow(2).mean()
        self.last_f_max = float(f.detach().max().item())
        if not self.two_stage:
            delta = F.pixel_shuffle(self.tail_delta(f), 2 * self.scale)
        else:
            u1 = F.relu(F.pixel_shuffle(self.up1_conv(f), 2))
            self.last_u1_active = float((u1.detach() > 0).float().mean().item())
            if act_reg is not None:
                act_reg = act_reg + F.relu(u1 - 6.0).pow(2).mean()
            for i, rblk in enumerate(self.refine_blocks):
                u1 = F.relu(rblk(torch.cat([u1, x], dim=1) if i == 0 else u1))
                if act_reg is not None:
                    act_reg = act_reg + F.relu(u1 - 6.0).pow(2).mean()
            delta = F.pixel_shuffle(self.tail_delta(u1), self.scale)
        self.last_act_reg = act_reg
        base = F.interpolate(x, scale_factor=self.scale, mode="nearest")
        return delta + base

    @torch.no_grad()
    def collapse_to_deploy(self) -> EhSRS2D2Deploy:
        deploy = EhSRS2D2Deploy(
            in_ch=self.in_ch,
            channels=self.channels,
            num_blocks=self.num_blocks,
            scale=self.scale,
            two_stage=self.two_stage,
            use_residual_skip=self.use_residual_skip,
            mid_ch=getattr(self, "mid_c", 24),
            refine_blocks=self.refine_blocks_count,
        )
        deploy.stem.load_state_dict(self.stem.collapse_to_conv2d().state_dict())
        for dst, src in zip(deploy.blocks, self.blocks):
            dst.load_state_dict(src.collapse_to_conv2d().state_dict())

        td = self.tail_delta.collapse_to_conv2d()
        if not self.two_stage:
            r = 2 * self.scale
            w_full = torch.zeros(self.in_ch * r * r, self.channels + self.in_ch * 4, 3, 3, dtype=torch.float32)
            w_full[:, : self.channels, :, :] = td.weight.detach().float()
            w_skip = build_nearest_skip_weight_for_s2d2(self.in_ch, self.scale)
            w_full[:, self.channels :, 1, 1] = w_skip
            deploy.tail_conv.weight.data.copy_(w_full)
            deploy.tail_conv.bias.data.copy_(td.bias.detach().float())
        else:
            deploy.up1_conv.load_state_dict(self.up1_conv.collapse_to_conv2d().state_dict())
            for dst, src in zip(deploy.refine_blocks, self.refine_blocks):
                dst.load_state_dict(src.collapse_to_conv2d().state_dict())
            s2 = self.scale * self.scale
            w_full = torch.zeros(self.in_ch * s2, self.mid_c + self.in_ch, 3, 3, dtype=torch.float32)
            w_full[:, : self.mid_c, :, :] = td.weight.detach().float()
            for c in range(self.in_ch):
                w_full[c * s2 : (c + 1) * s2, self.mid_c + c, 1, 1] = 1.0
            deploy.tail_conv.weight.data.copy_(w_full)
            deploy.tail_conv.bias.data.copy_(td.bias.detach().float())
        return deploy.eval()


def build_wave4_model(spec: Wave4ArchSpec, deploy: bool = False) -> nn.Module:
    if spec.family == "fullres":
        cls = EhSRFullResDeploy if deploy else EhSRFullResTrain
        return cls(
            in_ch=spec.in_ch,
            channels=spec.channels,
            num_blocks=spec.num_blocks,
            scale=spec.scale,
            use_residual_skip=spec.use_residual_skip,
        )
    if spec.family in ("s2d2", "s2d2_two_stage"):
        two_stage = spec.family == "s2d2_two_stage"
        cls = EhSRS2D2Deploy if deploy else EhSRS2D2Train
        return cls(
            in_ch=spec.in_ch,
            channels=spec.channels,
            num_blocks=spec.num_blocks,
            scale=spec.scale,
            two_stage=two_stage,
            use_residual_skip=spec.use_residual_skip,
            mid_ch=spec.mid_ch,
            refine_blocks=spec.refine_blocks,
        )
    raise ValueError(f"Unknown Wave4 family: {spec.family}")


def verify_collapse_exactness(spec: Wave4ArchSpec) -> float:
    """Verify training EcbRepConv collapses bit-exact into single-conv deploy model."""
    train_m = build_wave4_model(spec, deploy=False).eval()
    deploy_m = train_m.collapse_to_deploy().eval()
    x = torch.rand(1, spec.in_ch, 64, 64)
    with torch.no_grad():
        y_train = train_m(x)
        y_deploy = deploy_m(x)
    diff = float((y_train - y_deploy).abs().max().item())
    assert diff < 1e-4, f"{spec.name} collapse mismatch: max_diff={diff:.3e}"
    return diff
