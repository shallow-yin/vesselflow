# Data and artifact contract

The public demo needs no external data. Medical training/evaluation expects a
JSON Lines manifest and NumPy arrays. Paths are relative to the manifest file.
Every sample ID must be unique across the entire manifest.

```json
{"id":"train_001","split":"train","image_tokens":"tokens/train_001_image.npy","mask_tokens":"tokens/train_001_mask.npy","mask":"masks/train_001.npy"}
{"id":"train_001_aug0","split":"train","parent":"train_001","image_tokens":"tokens/train_001_aug0_image.npy","mask_tokens":"tokens/train_001_aug0_mask.npy","mask":"masks/train_001_aug0.npy"}
{"id":"val_001","split":"val","image_tokens":"tokens/val_001_image.npy","mask_tokens":"tokens/val_001_mask.npy","mask":"masks/val_001.npy"}
```

For full v8c, each token array has shape `[512,1024]`; masks have shape
`[128,128,128]` or `[1,128,128,128]` and binary values 0/1. Evaluation can omit
`mask_tokens`: it loads only image tokens and the GT voxel mask for scoring.

## External encoding

Generate image and mask tokens with the same compatible frozen 3DINO-ViT-L/16
encoder. Use patch size 16, channel width 1024, zeroed positional embeddings,
per-image z-score normalization and no mask intensity normalization. Keep a
record of the exact encoder weight digest and preprocessing version alongside
your cache. This repository accepts the resulting arrays and does not vendor
the 3DINO model code or its pretrained weights.

Retain the voxel mask because the decoder task loss operates at full resolution.
Applying geometric transforms only to already encoded tokens is not equivalent
to voxel augmentation followed by encoding. An offline augmented view must use
the same geometric transform for image and mask and be re-encoded using the
same encoder conventions. The historical cache used nearest-neighbor masks.

## Leakage prevention

Create raw train/validation/test splits before augmentation. Each augmented
record must name a raw training parent. The manifest loader rejects augmented
validation/test rows, non-training parents and duplicate IDs. Training draws
raw or augmented rows independently at the configured ratio; 20% is an expected
sampling fraction, not a guarantee for every micro-batch.

Split at patient/volume level before patch extraction when your dataset contains
multiple related patches. The manifest parent check cannot detect undisclosed
patient relationships or leakage already present in the raw split.

## Initial weights

The full training command requires a compatible v8c checkpoint with `dit.*` and
`decoder.*` tensors, optionally under a Lightning `flow.` prefix. Only those
tensors are selected and loaded strictly. The optimizer is newly initialized.
Use trusted tensor-compatible checkpoints; arbitrary pickled Python objects
are intentionally not accepted by the `weights_only=True` loader.

The historical C experiment initialized from an earlier 13,500-step v8 SFT
checkpoint and then trained a fresh 13,000-step run. The example configuration
describes that continuation recipe, not training the foundation encoder from
scratch. Without a compatible encoder/cache/decoder/checkpoint set, use the CPU
demo rather than claiming a reproduction of the historical results.
