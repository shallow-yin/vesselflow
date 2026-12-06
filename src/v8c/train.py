"""Single-device continuation from an externally supplied research checkpoint."""
import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from .model import V8CBackbone
from .decoder import Token3DDecoder
from .flow import VesselFlow, load_research_weights
from .data import TokenDataset, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/v8c.json")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/train")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory to preserve prior runs")
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(cfg, indent=2))
    records = read_manifest(args.manifest)
    raw = TokenDataset([r for r in records if r["split"] == "train" and not r.get("parent")])
    aug = TokenDataset([r for r in records if r["split"] == "train" and r.get("parent")])
    if not len(raw) or (cfg["augmentation_fraction"] and not len(aug)):
        raise ValueError("Training manifest needs raw and augmented training rows")
    model = VesselFlow(V8CBackbone(**cfg["model"]), Token3DDecoder(gradient_checkpointing=True,
                                                               checkpoint_frozen=True))
    load_research_weights(model, args.checkpoint)
    model = model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.dit.parameters(), lr=cfg["lr"], weight_decay=0.01)
    csv_file = (output / "metrics.csv").open("w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=["step", "loss", "token_loss", "decoder_loss"])
    writer.writeheader()
    device_type = torch.device(args.device).type
    for step in range(cfg["steps"]):
        optimizer.zero_grad(set_to_none=True)
        sums = dict(loss=0.0, token_loss=0.0, decoder_loss=0.0)
        for _ in range(cfg["accumulation"]):
            samples = []
            for _ in range(cfg["batch_size"]):
                dataset = aug if random.random() < cfg["augmentation_fraction"] else raw
                samples.append(dataset[random.randrange(len(dataset))])
            image, target, mask = [torch.stack(values).to(args.device) for values in zip(*samples)]
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
                losses = model.objective(image, target, mask, step=step,
                                          use_decoder=step % cfg["decoder_every"] == 0)
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError(f"Nonfinite loss at optimizer step {step}")
            (losses["loss"] / cfg["accumulation"]).backward()
            for key in sums:
                sums[key] += float(losses[key].detach()) / cfg["accumulation"]
        torch.nn.utils.clip_grad_norm_(model.dit.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        writer.writerow({"step": step + 1, **sums})
        csv_file.flush()
        if (step + 1) % 20 == 0 or step == 0:
            print(json.dumps({"step": step + 1, **sums}), flush=True)
        if (step + 1) % cfg["checkpoint_every"] == 0 or step + 1 == cfg["steps"]:
            temporary = output / "last.tmp"
            torch.save({"state_dict": model.state_dict(), "config": cfg, "step": step + 1,
                        "optimizer": optimizer.state_dict()}, temporary)
            temporary.replace(output / "last.pt")
    csv_file.close()


if __name__ == "__main__":
    main()
