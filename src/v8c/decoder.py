# SPDX-License-Identifier: GPL-3.0-only
# Extracted from the vesselFM research workspace; see THIRD_PARTY_NOTICES.md.
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Sequence
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as gradient_checkpoint

def tokens_to_grid(tokens: Tensor, grid_size: Sequence[int] = (8, 8, 8)) -> Tensor:
    grid = tuple(int(value) for value in grid_size)
    if tokens.ndim != 3 or tokens.shape[1] != math.prod(grid):
        raise ValueError(f"Expected tokens [B,{math.prod(grid)},C], got {tuple(tokens.shape)}")
    return tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], *grid)

class _ResidualConv3d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.block(x))

class _UpBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.proj = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )
        self.residual = _ResidualConv3d(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False)
        return self.residual(self.proj(x))

class Token3DDecoder(nn.Module):
    """Decode an 8^3 DINO token grid into a 128^3 mask logit volume."""

    def __init__(self, token_dim: int = 1024, output_size: Sequence[int] = (128, 128, 128), grid_size: Sequence[int] = (8, 8, 8), gradient_checkpointing: bool = False, checkpoint_frozen: bool = False) -> None:
        super().__init__()
        self.output_size = tuple(int(value) for value in output_size)
        self.grid_size = tuple(int(value) for value in grid_size)
        self.input_proj = nn.Sequential(nn.Conv3d(token_dim, 320, 1), nn.GroupNorm(8, 320), nn.GELU())
        self.blocks = nn.ModuleList([_UpBlock3d(320, 256), _UpBlock3d(256, 128), _UpBlock3d(128, 64), _UpBlock3d(64, 32)])
        self.head = nn.Conv3d(32, 1, 1)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.checkpoint_frozen = bool(checkpoint_frozen)

    def forward(self, tokens: Tensor) -> Tensor:
        x = tokens_to_grid(tokens, self.grid_size) if tokens.ndim == 3 else tokens
        if x.ndim != 5:
            raise ValueError("Decoder input must be [B,N,C] or [B,C,D,H,W]")
        x = self.input_proj(x)
        for block in self.blocks:
            checkpoint = self.gradient_checkpointing and (self.training or (self.checkpoint_frozen and x.requires_grad))
            x = gradient_checkpoint(block, x, use_reentrant=False) if checkpoint else block(x)
        if tuple(x.shape[-3:]) != self.output_size:
            x = F.interpolate(x, size=self.output_size, mode="trilinear", align_corners=False)
        return self.head(x)
