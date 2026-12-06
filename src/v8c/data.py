"""Explicit manifests keep augmented parents inside the training split."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def read_manifest(path):
    path = Path(path)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = {r["id"] for r in records}
    if len(ids) != len(records):
        raise ValueError("Duplicate sample IDs")
    raw_train = {r["id"] for r in records if r["split"] == "train" and not r.get("parent")}
    for record in records:
        if record["split"] not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if record.get("parent") and (record["split"] != "train" or record["parent"] not in raw_train):
            raise ValueError("Augmented parents must belong to raw train; validation leakage detected")
        for field in ("image_tokens", "mask_tokens", "mask"):
            if field in record:
                record[field] = str((path.parent / record[field]).resolve())
    return records


class TokenDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = torch.from_numpy(np.load(record["image_tokens"], allow_pickle=False).copy()).float()
        mask_tokens = torch.from_numpy(np.load(record["mask_tokens"], allow_pickle=False).copy()).float()
        mask = torch.from_numpy(np.load(record["mask"], allow_pickle=False).copy()).float()
        if mask.ndim == 3:
            mask = mask.unsqueeze(0)
        if image.ndim != 2 or mask_tokens.shape != image.shape or mask.ndim != 4 or mask.shape[0] != 1:
            raise ValueError(f"Invalid token/mask shapes for {record['id']}")
        if not all(torch.isfinite(t).all() for t in (image, mask_tokens, mask)):
            raise ValueError(f"Nonfinite sample: {record['id']}")
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("Masks must be binary")
        return image, mask_tokens, mask
