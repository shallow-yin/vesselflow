"""Evaluate cached image tokens without passing GT into the model sampler."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .model import V8CBackbone
from .decoder import Token3DDecoder
from .flow import VesselFlow, load_research_weights
from .data import read_manifest
from .metrics import binary_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v8c.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--jump", type=float)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="outputs/evaluation.json")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    model = VesselFlow(V8CBackbone(**cfg["model"]), Token3DDecoder())
    load_research_weights(model, args.checkpoint)
    model = model.to(args.device).eval()
    rows = []
    with torch.inference_mode():
        for record in read_manifest(args.manifest):
            if record["split"] != args.split:
                continue
            image = torch.from_numpy(np.load(record["image_tokens"], allow_pickle=False)).float()[None].to(args.device)
            seed = int.from_bytes(hashlib.sha256(f"{cfg['seed']}:{record['id']}".encode()).digest()[:8], "little")
            generator = torch.Generator(device=args.device).manual_seed(seed)
            noise = torch.randn(image.shape, generator=generator, device=args.device)
            tokens = model.sample(image, steps=args.steps, noise=noise, jump=args.jump)
            probability = model.decoder(tokens).sigmoid()[0, 0].cpu().numpy()
            truth = np.load(record["mask"], allow_pickle=False).squeeze() > 0.5
            if probability.shape != truth.shape:
                raise ValueError("Prediction and GT shapes differ")
            rows.append({"id": record["id"], **binary_metrics(probability >= args.threshold, truth)})
    if not rows:
        raise ValueError("No evaluation records")
    report = {"n": len(rows), "steps": args.steps, "jump": args.jump, "threshold": args.threshold,
              "aggregate": {k: float(np.mean([r[k] for r in rows])) for k in ("dice", "cldice")}, "rows": rows}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["aggregate"], indent=2))


if __name__ == "__main__":
    main()
