# SPDX-License-Identifier: GPL-3.0-only
"""Velocity FM, region weighting, scheduled decoder loss, and Euler sampling."""
from dataclasses import replace
import torch
from torch import nn
from .losses import DecoderLossConfig, decoder_loss, patch_presence


def loss_schedule(step, start=6000, end=10000):
    fraction = min(1.0, max(0.0, (step - start) / (end - start)))
    return DecoderLossConfig(
        dice_weight=0.3, cldice_weight=0.2, bce_weight=0.20 - 0.05 * fraction,
        tversky_weight=0.30 - 0.05 * fraction, occupancy_weight=1.0 - 0.9 * fraction,
        foreground_weight=1.0, bce_weight_mode="capped", max_positive_weight=4.0,
        skeleton_mode="soft", skeleton_iterations=6)


def region_loss(prediction, target, presence):
    error = (prediction.float() - target.float()).square().mean(-1, keepdim=True)
    fg_count, bg_count = presence.sum((1, 2)), (1 - presence).sum((1, 2))
    fg = (error * presence).sum((1, 2)) / fg_count.clamp_min(1)
    bg = (error * (1 - presence)).sum((1, 2)) / bg_count.clamp_min(1)
    fg_weight, bg_weight = 4.0 * (fg_count > 0), 1.0 * (bg_count > 0)
    return ((fg_weight * fg + bg_weight * bg) / (fg_weight + bg_weight).clamp_min(1e-6)).mean()


class VesselFlow(nn.Module):
    def __init__(self, dit, decoder):
        super().__init__()
        self.dit, self.decoder = dit, decoder
        self.decoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.decoder.eval()
        return self

    def objective(self, image_tokens, mask_tokens, mask, step=0, time=None, noise=None,
                  use_decoder=True, decoder_config=None):
        batch = image_tokens.shape[0]
        if time is None:
            concentration = image_tokens.new_tensor(1.5, dtype=torch.float32)
            time = torch.distributions.Beta(concentration, concentration).sample((batch,)).clamp(1e-4, 1-1e-4)
        noise = torch.randn_like(mask_tokens) if noise is None else noise
        state = torch.lerp(noise.float(), mask_tokens.float(), time[:, None, None])
        velocity = self.dit(state, image_tokens.float(), time)
        token_loss = region_loss(velocity, mask_tokens.float() - noise,
                                 patch_presence(mask, self.dit.grid_size, self.dit.spatial_size))
        voxel_loss = token_loss.new_zeros(())
        if use_decoder:
            endpoint = state + (1 - time[:, None, None]) * velocity
            # Frozen decoder parameters still propagate gradients to the DiT.
            logits = self.decoder(endpoint)
            config = loss_schedule(step) if decoder_config is None else decoder_config
            voxel_loss = decoder_loss(logits.float(), mask.float(), config)["loss"]
        return {"loss": token_loss + voxel_loss, "token_loss": token_loss, "decoder_loss": voxel_loss}

    @torch.no_grad()
    def sample(self, image_tokens, steps=1, noise=None, jump=None):
        if steps < 1 or (jump is not None and (steps != 2 or not 0 < jump < 1)):
            raise ValueError("Use positive steps; dense jump requires steps=2 and 0<jump<1")
        state = torch.randn_like(image_tokens) if noise is None else noise.clone().to(image_tokens)
        grid = [0.0, jump, 1.0] if jump is not None else [i / steps for i in range(steps + 1)]
        for left, right in zip(grid[:-1], grid[1:]):
            time = torch.full((state.shape[0],), left, device=state.device, dtype=state.dtype)
            state = state + (right-left) * self.dit(state, image_tokens, time)
        return state


def load_research_weights(model, path):
    """Load only tensor state from an external v8c Lightning checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload)
    selected = {}
    for key, value in state.items():
        key = key.removeprefix("flow.")
        if key.startswith(("dit.", "decoder.")):
            selected[key] = value
    if not selected:
        raise ValueError("No dit/decoder tensors found in checkpoint")
    model.load_state_dict(selected, strict=True)
