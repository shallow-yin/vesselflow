# SPDX-License-Identifier: GPL-3.0-only
"""Four-block v8c backbone, with parameter names compatible with research weights."""
import math
import torch
from torch import nn
from .attention import (TimestepEmbedder, RotaryDiTBlock, VascularKeyAdapter,
                        MultiScaleRotarySplitKVAttention, make_3d_positions,
                        apply_3d_rope, _scaled_attention)


class StateBlock(nn.Module):
    """Parallel mask self-attention, MLP and image cross-attention residuals."""
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.cross_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3)
        self.self_proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)),
                                 nn.GELU(approximate="tanh"), nn.Linear(int(dim * mlp_ratio), dim))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))

    def forward(self, state, time, positions, cross_attention, keys, values, grid_positions):
        shift, scale = self.modulation(time).chunk(2, dim=-1)
        normalized = self.norm(state) * (1 + scale[:, None]) + shift[:, None]
        batch, count, dim = state.shape
        q, k, value = self.qkv(normalized).reshape(
            batch, count, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q = apply_3d_rope(q, positions)
        k = apply_3d_rope(k, positions)
        attended = _scaled_attention(q, k, value).transpose(1, 2).reshape(batch, count, dim)
        cross = cross_attention(normalized, keys, values, positions, positions,
                                grid_positions, grid_positions)
        return state + (self.self_proj(attended) + self.mlp(self.cross_norm(normalized))) + cross


class V8CBackbone(nn.Module):
    def __init__(self, token_dim=1024, model_dim=1024, depth=4, heads=8,
                 grid_size=(8, 8, 8), spatial_size=(128, 128, 128)):
        super().__init__()
        if heads != 8 or model_dim % heads:
            raise ValueError("v8c uses eight heads with a divisible model dimension")
        self.token_dim, self.model_dim = token_dim, model_dim
        self.grid_size, self.spatial_size = tuple(grid_size), tuple(spatial_size)
        self.token_count = math.prod(grid_size)
        self.vascular_in = nn.Linear(token_dim, model_dim)
        self.image_in = nn.Linear(token_dim, model_dim)
        self.vascular_query = nn.Parameter(torch.empty(1, self.token_count, model_dim))
        nn.init.normal_(self.vascular_query, std=0.02)
        self.time = TimestepEmbedder(model_dim)
        self.vascular_blocks = nn.ModuleList([StateBlock(model_dim, heads) for _ in range(depth)])
        self.image_blocks = nn.ModuleList([RotaryDiTBlock(model_dim, heads) for _ in range(depth)])
        self.vascular_key_adapters = nn.ModuleList([VascularKeyAdapter(model_dim, 4) for _ in range(depth)])
        self.vascular_reads_image = nn.ModuleList([
            MultiScaleRotarySplitKVAttention(model_dim, heads, spatial_head_counts=(4, 2, 2),
                                             spatial_sigmas=(1.0, 3.0), qk_norm=False)
            for _ in range(depth)])
        self.final_norm = nn.LayerNorm(model_dim)
        self.out = nn.Linear(model_dim, token_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, state, image, timestep):
        expected = (self.token_count, self.token_dim)
        if state.shape != image.shape or tuple(state.shape[1:]) != expected:
            raise ValueError(f"Expected matching [B,{expected[0]},{expected[1]}] tokens")
        if timestep.shape != (state.shape[0],):
            raise ValueError("timestep must be [B]")
        positions = make_3d_positions(self.grid_size, self.spatial_size,
                                      device=image.device, dtype=image.dtype)
        grid_positions = make_3d_positions(self.grid_size, self.grid_size,
                                           device=image.device, dtype=image.dtype)
        state = self.vascular_in(state) + self.vascular_query
        image_base = image_deep = self.image_in(image)
        time = self.time(timestep).to(image_base.dtype)
        for state_block, image_block, adapter, cross in zip(
            self.vascular_blocks, self.image_blocks, self.vascular_key_adapters,
            self.vascular_reads_image
        ):
            image_deep = image_block(image_deep, time, positions)
            keys = adapter(image_deep)
            values = 0.5 * image_base + 0.5 * image_deep
            state = state_block(state, time, positions, cross, keys, values, grid_positions)
        return self.out(self.final_norm(state))
