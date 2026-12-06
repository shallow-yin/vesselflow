"""CPU integration demo using synthetic vessels, toy tokens and a toy decoder."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from .model import V8CBackbone
from .flow import VesselFlow, loss_schedule


class ToyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Conv3d(32, 16, 3, padding=1), nn.GELU(), nn.Conv3d(16, 1, 1))

    def forward(self, tokens):
        grid = tokens.transpose(1, 2).reshape(-1, 32, 2, 2, 2)
        return self.head(F.interpolate(grid, size=(16, 16, 16), mode="trilinear", align_corners=False))


def phantom():
    z, y, x = torch.meshgrid(*[torch.arange(16).float() for _ in range(3)], indexing="ij")
    masks = []
    for offset in (-1.0, 1.0):
        vertical = (x - 8 - offset).square() + (y - 8).square() < 4
        branch = ((x - (8 + .5 * (z - 8)) - offset).square() + (y - 8).square() < 3) & (z > 7)
        masks.append((vertical | branch).float())
    return torch.stack(masks)[:, None]


def tokenise(volume, projection):
    patches = volume[:, 0].reshape(-1, 2, 8, 2, 8, 2, 8).permute(0, 1, 3, 5, 2, 4, 6)
    return patches.reshape(-1, 8, 512) @ projection


def preview(path, target, probability):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="620" height="355" viewBox="0 0 620 355">',
             '<rect width="620" height="355" fill="#101826"/>',
             '<text x="24" y="27" fill="white" font-family="sans-serif" font-size="17">Synthetic CPU demo — not a medical result</text>']
    for index, (label, values) in enumerate((("Ground truth", target), ("Toy model probability", probability))):
        left = 28 + index * 300
        parts.append(f'<text x="{left}" y="57" fill="#b4c9e2" font-family="sans-serif">{label}</text>')
        for y in range(16):
            for x in range(16):
                color = int(float(values[y, x].clamp(0, 1)) * 255)
                parts.append(f'<rect x="{left+x*16}" y="{72+y*16}" width="16" height="16" fill="rgb({color},{color},{color})"/>')
    parts.append('</svg>')
    path.write_text('\n'.join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--output", default="outputs/demo")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    torch.manual_seed(404)
    torch.set_num_threads(2)
    mask = phantom()
    image = mask * .8 + .15 * torch.randn_like(mask)
    projection = torch.randn(512, 32) / 512**.5
    targets, conditions = tokenise(mask, projection), tokenise(image, projection)
    decoder = ToyDecoder()
    opt_decoder = torch.optim.AdamW(decoder.parameters(), lr=.01)
    for _ in range(30):
        opt_decoder.zero_grad()
        F.binary_cross_entropy_with_logits(decoder(targets), mask).backward()
        opt_decoder.step()
    backbone = V8CBackbone(token_dim=32, model_dim=48, depth=4, grid_size=(2, 2, 2), spatial_size=(16, 16, 16))
    flow = VesselFlow(backbone, decoder).train()
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=.001)
    losses = []
    # Disable 16-voxel occupancy pooling for this 16^3 toy; full recipe keeps it.
    toy_config = replace(loss_schedule(0), occupancy_weight=0.0, skeleton_iterations=2)
    for step in range(args.steps):
        optimizer.zero_grad()
        terms = flow.objective(conditions, targets, mask, step, decoder_config=toy_config)
        if not torch.isfinite(terms["loss"]):
            raise FloatingPointError("Nonfinite demo loss")
        terms["loss"].backward()
        torch.nn.utils.clip_grad_norm_(backbone.parameters(), 1.0)
        optimizer.step()
        losses.append(float(terms["loss"].detach()))
    flow.eval()
    probability = flow.decoder(flow.sample(conditions, noise=torch.zeros_like(targets))).sigmoid().detach()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {"kind": "synthetic integration demo", "medical_performance_claim": False,
              "steps": args.steps, "losses": losses, "probability_shape": list(probability.shape),
              "decoder_frozen": not any(p.requires_grad for p in decoder.parameters())}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    preview(output / "preview.svg", mask[0, 0, :, 8, :], probability[0, 0, :, 8, :])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
