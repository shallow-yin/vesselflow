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

@dataclass(frozen=True)
class DecoderLossConfig:
    dice_weight: float = 0.5
    bce_weight: float = 0.3
    cldice_weight: float = 0.2
    foreground_weight: float = 4.0
    use_cldice: bool = True
    tversky_weight: float = 0.0
    tversky_alpha: float = 0.7
    tversky_beta: float = 0.3
    background_weight: float = 0.0
    occupancy_weight: float = 0.0
    bce_weight_mode: str = "legacy"
    max_positive_weight: float = 4.0
    skeleton_mode: str = "legacy"
    skeleton_iterations: int = 6

def _soft_dice_loss(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    probability = logits.sigmoid().float()
    target = target.float()
    dims = tuple(range(1, probability.ndim))
    intersection = (probability * target).sum(dims)
    return (1 - (2 * intersection + eps) / (probability.sum(dims) + target.sum(dims) + eps)).mean()

def _soft_cldice_loss(logits: Tensor, target: Tensor, iterations: int = 3, eps: float = 1e-6, mode: str = "legacy") -> Tensor:
    def skeleton(volume: Tensor) -> Tensor:
        if mode == "soft":
            def erode(x):
                return torch.minimum(torch.minimum(
                    -F.max_pool3d(-x, (3, 1, 1), 1, (1, 0, 0)),
                    -F.max_pool3d(-x, (1, 3, 1), 1, (0, 1, 0))),
                    -F.max_pool3d(-x, (1, 1, 3), 1, (0, 0, 1)))
            result = F.relu(volume - F.max_pool3d(erode(volume), 3, 1, 1))
            for _ in range(iterations):
                volume = erode(volume)
                delta = F.relu(volume - F.max_pool3d(erode(volume), 3, 1, 1))
                result = result + F.relu(delta - result * delta)
            return result
        if mode != "legacy":
            raise ValueError(f"Unknown skeleton mode: {mode}")
        result = torch.zeros_like(volume)
        for _ in range(iterations):
            eroded = -F.max_pool3d(-volume, 3, 1, 1)
            result = torch.maximum(result, volume - F.max_pool3d(eroded, 3, 1, 1))
            volume = eroded
        return result
    probability, target = logits.float().sigmoid(), target.float()
    pred_skeleton, target_skeleton = skeleton(probability), skeleton(target)
    dims = tuple(range(1, probability.ndim))
    precision = (pred_skeleton * target).sum(dims) / pred_skeleton.sum(dims).clamp_min(eps)
    sensitivity = (target_skeleton * probability).sum(dims) / target_skeleton.sum(dims).clamp_min(eps)
    loss = 1 - 2 * precision * sensitivity / (precision + sensitivity + eps)
    if mode == "soft":
        # Empty GT has no centerline; BCE/Tversky supervise it instead.
        valid = (target_skeleton.sum(dims) > eps).float()
        return (loss * valid).sum() / valid.sum().clamp_min(1)
    return loss.mean()

def _soft_tversky_loss(logits: Tensor, target: Tensor, alpha: float = 0.7, beta: float = 0.3, eps: float = 1e-6) -> Tensor:
    probability, target = logits.sigmoid().float(), target.float()
    dims = tuple(range(1, probability.ndim))
    tp = (probability * target).sum(dims)
    fp = (probability * (1.0 - target)).sum(dims)
    fn = ((1.0 - probability) * target).sum(dims)
    score = (tp + eps) / (tp + float(alpha) * fp + float(beta) * fn + eps)
    return (1.0 - score).mean()

def patch_presence(mask: Tensor, grid_size: Sequence[int], spatial_size: Sequence[int]) -> Tensor:
    """Per-token patch *presence* ``[B, N, 1]`` from a voxel mask.

    Token ``n`` of the DiT reads the 16^3 voxel block ``(z//16, y//16, x//16)`` of
    a 128^3 volume, so a per-token supervision signal has to be pooled over that
    same block, in the same ``(z, y, x)`` flatten order the token positions use.
    The patch size is *derived* from the spatial size and the grid and both the
    resolution mismatch and the divisibility are checked, because
    ``adaptive_max_pool3d`` happily answers a differently-partitioned volume --
    a 128^3 mask scored against a 64^3 ``image_spatial_size`` pools down to 8^3
    either way -- with silently misaligned targets, which trains the gate
    against the wrong patches and looks like nothing more than a gate that
    never converges.

    Presence (any vessel voxel in the block) is deliberately not the decoder's
    occupancy (the *fraction* of vessel voxels, see ``_patch_occupancy_loss``):
    the gate decides whether a token carries vasculature at all.
    """
    if mask.ndim == 4:
        mask = mask.unsqueeze(1)
    if mask.ndim != 5:
        raise ValueError(f"mask must be [B,1,D,H,W] or [B,D,H,W], got {tuple(mask.shape)}")
    spatial = tuple(int(value) for value in spatial_size)
    grid = tuple(int(value) for value in grid_size)
    if len(grid) != 3 or len(spatial) != 3:
        raise ValueError(f"grid_size {grid} and spatial_size {spatial} must be 3D")
    if tuple(mask.shape[-3:]) != spatial:
        raise ValueError(
            f"mask spatial size {tuple(mask.shape[-3:])} does not match the "
            f"image spatial size {spatial}; patch presence would be misaligned"
        )
    if any(size % count for size, count in zip(spatial, grid)):
        raise ValueError(f"spatial size {spatial} is not divisible by grid {grid}")
    patch = tuple(size // count for size, count in zip(spatial, grid))
    return F.max_pool3d(mask.float(), kernel_size=patch, stride=patch).flatten(2).transpose(1, 2)

def _patch_occupancy_loss(logits: Tensor, target: Tensor, patch_size: int = 16) -> Tensor:
    probability = logits.sigmoid().float()
    target = target.float()
    pred_occ = F.avg_pool3d(probability, patch_size, patch_size)
    target_occ = F.avg_pool3d(target, patch_size, patch_size)
    return F.l1_loss(pred_occ, target_occ)

def decoder_loss(logits: Tensor, target: Tensor, config: DecoderLossConfig = DecoderLossConfig()) -> dict[str, Tensor]:
    target = target.float()
    positive = target.sum().clamp_min(1.0)
    # Legacy recipes/checkpoints retain their exact objective. New experiments
    # cap per-sample imbalance so batch composition cannot change the weight.
    if config.bce_weight_mode == "legacy":
        positive_weight = config.foreground_weight * (target.numel() - positive) / positive
    elif config.bce_weight_mode == "capped":
        positive = target.flatten(1).sum(1).clamp_min(1)
        positive_weight = (config.foreground_weight * (target[0].numel() - positive) / positive).clamp(1, config.max_positive_weight)
        positive_weight = positive_weight.view(-1, 1, 1, 1, 1)
    else:
        raise ValueError(f"Unknown BCE weight mode: {config.bce_weight_mode}")
    bce_map = F.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=positive_weight, reduction="none")
    if config.background_weight > 0.0:
        bce_map = bce_map * (target + (1.0 - target) * float(config.background_weight))
    bce = bce_map.mean()
    dice = _soft_dice_loss(logits, target)
    cldice = _soft_cldice_loss(logits, target, iterations=3 if config.skeleton_mode == "legacy" else config.skeleton_iterations, mode=config.skeleton_mode) if config.use_cldice else logits.new_zeros(())
    tversky = _soft_tversky_loss(logits, target, config.tversky_alpha, config.tversky_beta) if config.tversky_weight > 0.0 else logits.new_zeros(())
    occupancy = _patch_occupancy_loss(logits, target) if config.occupancy_weight > 0.0 else logits.new_zeros(())
    total = (config.dice_weight * dice + config.bce_weight * bce + config.cldice_weight * cldice
             + config.tversky_weight * tversky + config.occupancy_weight * occupancy)
    return {"loss": total, "dice": dice, "bce": bce, "cldice": cldice, "tversky": tversky, "occupancy": occupancy}
