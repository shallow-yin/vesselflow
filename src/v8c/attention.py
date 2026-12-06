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

def make_3d_positions(grid_size: Sequence[int], spatial_size: Sequence[int], *, device: torch.device, dtype: torch.dtype) -> Tensor:
    axes = [(torch.arange(count, device=device, dtype=dtype) + 0.5) * (float(extent) / count) for count, extent in zip(grid_size, spatial_size)]
    zz, yy, xx = torch.meshgrid(*axes, indexing="ij")
    return torch.stack((zz, yy, xx), dim=-1).reshape(-1, 3)

def apply_3d_rope(x: Tensor, positions: Tensor, base: float = 10000.0) -> Tensor:
    even_dim = (x.shape[-1] // 2) * 2
    if even_dim == 0:
        return x
    pairs = even_dim // 2
    pair_ids = torch.arange(pairs, device=x.device)
    axes = pair_ids % 3
    frequency_ids = torch.div(pair_ids, 3, rounding_mode="floor")
    frequencies = torch.pow(torch.as_tensor(base, device=x.device), -frequency_ids.float() / max(1, math.ceil(pairs / 3))).to(x.dtype)
    angles = positions.to(x.dtype)[:, axes] * frequencies
    cos, sin = angles.cos()[None, None], angles.sin()[None, None]
    paired = x[..., :even_dim].reshape(*x.shape[:-1], pairs, 2)
    rotated = torch.stack((paired[..., 0] * cos - paired[..., 1] * sin, paired[..., 0] * sin + paired[..., 1] * cos), dim=-1).flatten(-2)
    return rotated if even_dim == x.shape[-1] else torch.cat((rotated, x[..., even_dim:]), dim=-1)

class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, frequency_dim: int = 256) -> None:
        super().__init__()
        self.frequency_dim = int(frequency_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.frequency_dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, timestep: Tensor) -> Tensor:
        half = self.frequency_dim // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=timestep.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angles = timestep.float()[:, None] * frequencies[None]
        embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        if embedding.shape[-1] < self.frequency_dim:
            embedding = F.pad(embedding, (0, self.frequency_dim - embedding.shape[-1]))
        return self.mlp(embedding.to(dtype=self.mlp[0].weight.dtype))

def _qk_logit_scale(num_heads: int, head_dim: int, enabled: bool) -> nn.Parameter | None:
    """Per-head QK-normalization temperature with standard-attention scale."""
    if not enabled:
        return None
    initial = math.log(math.sqrt(float(head_dim)))
    return nn.Parameter(torch.full((int(num_heads), 1, 1), initial))

def _scaled_attention(
    q: Tensor,
    k: Tensor,
    value: Tensor,
    *,
    qk_logit_scale: Tensor | None = None,
    attention_bias: Tensor | None = None,
    dropout_p: float = 0.0,
) -> Tensor:
    """SDPA with optional per-head QK normalization and additive bias.

    The no-option path deliberately remains PyTorch SDPA so v1-v3 checkpoint
    behaviour is unchanged. Optional spatial bias and normalized cosine logits
    are also passed through fused SDPA to avoid materializing the full attention
    matrix; only the normalization reduction is evaluated in fp32.
    """
    if qk_logit_scale is None and attention_bias is None:
        return F.scaled_dot_product_attention(q, k, value, dropout_p=dropout_p)

    if qk_logit_scale is None:
        return F.scaled_dot_product_attention(
            q,
            k,
            value,
            attn_mask=None if attention_bias is None else attention_bias.to(dtype=q.dtype),
            dropout_p=dropout_p,
        )
    else:
        q = F.normalize(q.float(), dim=-1).to(dtype=q.dtype)
        k = F.normalize(k.float(), dim=-1).to(dtype=k.dtype)
        # A bounded learned temperature prevents cosine attention from becoming
        # either flat or arbitrarily saturated.  sqrt(head_dim) reproduces the
        # initial logit variance of ordinary scaled dot-product attention.
        scale = qk_logit_scale.clamp(max=math.log(100.0)).exp()[None].to(dtype=q.dtype)
        q = q * scale
        return F.scaled_dot_product_attention(
            q,
            k,
            value,
            attn_mask=None if attention_bias is None else attention_bias.to(dtype=q.dtype),
            dropout_p=dropout_p,
            scale=1.0,
        )

class RotaryDiTBlock(nn.Module):
    """AdaLN self-attention DiT block with explicit 3D RoPE coordinates."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        rope_base: float = 10000.0,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"DiT dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.rope_base = float(rope_base)
        self.dropout = float(dropout)
        self.qk_logit_scale = _qk_logit_scale(self.num_heads, self.head_dim, qk_norm)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        hidden = int(round(dim * mlp_ratio))
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

    @staticmethod
    def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
        return x * (1.0 + scale[:, None]) + shift[:, None]

    def forward(self, x: Tensor, timestep_embedding: Tensor, positions: Tensor) -> Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(timestep_embedding).chunk(6, dim=-1)
        qkv = self.qkv(self._modulate(self.norm1(x), shift1, scale1))
        batch, count, _ = qkv.shape
        qkv = qkv.reshape(batch, count, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, value = qkv.unbind(0)
        q = apply_3d_rope(q, positions, base=self.rope_base)
        k = apply_3d_rope(k, positions, base=self.rope_base)
        attention = _scaled_attention(
            q,
            k,
            value,
            qk_logit_scale=self.qk_logit_scale,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attention = attention.transpose(1, 2).reshape(batch, count, self.dim)
        x = x + gate1[:, None] * self.proj(attention)
        x = x + gate2[:, None] * self.mlp(self._modulate(self.norm2(x), shift2, scale2))
        return x

class MultiScaleRotarySplitKVAttention(nn.Module):
    """Split-K/V cross-attention with fixed local/mid/global head roles.

    Local and middle-range heads receive a Gaussian relative-distance bias in
    token-grid units.  The bias is soft: every head can still read every token.
    Global heads receive no bias.  QK normalization is an independent switch so
    head specialization and normalization can be measured in separate arms.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        rope_base: float = 10000.0,
        spatial_head_counts: Sequence[int] = (4, 2, 2),
        spatial_sigmas: Sequence[float] = (1.0, 3.0),
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        counts = tuple(int(value) for value in spatial_head_counts)
        sigmas = tuple(float(value) for value in spatial_sigmas)
        if len(counts) != 3 or any(value < 0 for value in counts) or sum(counts) != int(num_heads):
            raise ValueError(
                "spatial_head_counts must be [local, mid, global] non-negative "
                f"counts summing to num_heads={num_heads}, got {counts}"
            )
        if len(sigmas) != 2 or any(value <= 0.0 for value in sigmas):
            raise ValueError(f"spatial_sigmas must contain positive [local, mid] values, got {sigmas}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.rope_base = float(rope_base)
        self.spatial_head_counts = counts
        self.spatial_sigmas = sigmas
        self.query_norm = nn.LayerNorm(dim)
        self.key_norm = nn.LayerNorm(dim)
        self.value_norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.qk_logit_scale = _qk_logit_scale(self.num_heads, self.head_dim, qk_norm)

    def spatial_attention_bias(
        self, query_grid_positions: Tensor, context_grid_positions: Tensor
    ) -> Tensor | None:
        local_heads, mid_heads, _ = self.spatial_head_counts
        if local_heads + mid_heads == 0:
            return None
        delta = query_grid_positions[:, None, :].float() - context_grid_positions[None, :, :].float()
        distance_squared = delta.square().sum(dim=-1)
        biases = []
        for count, sigma in zip((local_heads, mid_heads), self.spatial_sigmas):
            if count:
                bias = -distance_squared / (2.0 * sigma * sigma)
                biases.append(bias[None].expand(count, -1, -1))
        global_heads = self.spatial_head_counts[2]
        if global_heads:
            biases.append(distance_squared.new_zeros((global_heads, *distance_squared.shape)))
        return torch.cat(biases, dim=0)[None]

    def forward(
        self,
        query: Tensor,
        key_context: Tensor,
        value_context: Tensor,
        query_positions: Tensor,
        context_positions: Tensor,
        query_grid_positions: Tensor,
        context_grid_positions: Tensor,
    ) -> Tensor:
        if key_context.shape != value_context.shape:
            raise ValueError(
                "key and value contexts must share a shape, got "
                f"{tuple(key_context.shape)} and {tuple(value_context.shape)}"
            )
        batch, query_count, _ = query.shape
        context_count = key_context.shape[1]
        q = self.query(self.query_norm(query)).reshape(
            batch, query_count, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.key(self.key_norm(key_context)).reshape(
            batch, context_count, self.num_heads, self.head_dim
        ).transpose(1, 2)
        value = self.value(self.value_norm(value_context)).reshape(
            batch, context_count, self.num_heads, self.head_dim
        ).transpose(1, 2)
        q = apply_3d_rope(q, query_positions, base=self.rope_base)
        k = apply_3d_rope(k, context_positions, base=self.rope_base)
        attended = _scaled_attention(
            q,
            k,
            value,
            qk_logit_scale=self.qk_logit_scale,
            attention_bias=self.spatial_attention_bias(query_grid_positions, context_grid_positions),
        )
        attended = attended.transpose(1, 2).reshape(batch, query_count, self.dim)
        return self.out(attended)

class VascularKeyAdapter(nn.Module):
    """Lightweight residual adapter used only on the attention key path."""

    def __init__(self, dim: int, bottleneck_ratio: int = 4) -> None:
        super().__init__()
        if int(bottleneck_ratio) < 1:
            raise ValueError("bottleneck_ratio must be >= 1")
        hidden = max(1, int(dim) // int(bottleneck_ratio))
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, hidden)
        self.activation = nn.SiLU()
        self.up = nn.Linear(hidden, dim)
        # Begin as an identity mapping, then learn a task-specific key offset.
        # This keeps the initial optimization equivalent to unadapted K/V while
        # still giving the adapter gradients from the first training step.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, image: Tensor) -> Tensor:
        return image + self.up(self.activation(self.down(self.norm(image))))
