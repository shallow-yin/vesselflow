# VesselFlow — V8C

**Image-conditioned flow matching for 3D blood vessel segmentation.**

A compact research engineering project built around a four-block dual-stream
Transformer, cached 3DINO representations, and a frozen volumetric decoder.
The main engineering question is how to generate useful vessel latents with
one or two model evaluations while keeping training affordable.

This repository packages the **v8 C experiment** from a vesselFM research
workspace. It is a research extension, not the official vesselFM or 3DINO
implementation. The contributions presented here are the conditional flow
pipeline, attention design, training recipe, and experimental analysis;
the pretrained foundation encoder is upstream work.

[中文面试说明](docs/INTERVIEW_ZH.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Data contract](docs/DATA.md) · [Experiment provenance](docs/EXPERIMENTS.md)

## Try it in a few minutes

Python 3.10+ is required. Install a suitable PyTorch build for your machine first.

```bash
git clone https://github.com/shallow-yin/vesselflow.git
cd vesselflow
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
python -m v8c.demo --steps 8 --output outputs/demo
python -m unittest discover -s tests -v
```

The CPU demo creates synthetic branching tubes, prepares toy tokens, trains a
tiny decoder, freezes it, and executes the four-block FM training and sampling
path. It writes a loss report and `outputs/demo/preview.svg`. **It validates
integration; it does not reproduce medical segmentation performance.**

![Synthetic integration example](docs/assets/demo.svg)

## How it works

```text
Image ── frozen 3DINO ── image tokens I ───────────────┐
                                                    │ K: adapted deep I
Gaussian noise z ── interpolated mask state M ── 4 × dual-stream DiT
                                                    │ V: shallow/deep I blend
                                                    ▼
                                            predicted velocity v
                                                    │ Euler integration
                                                    ▼
                                            generated mask tokens
                                                    │ frozen 3D decoder
                                                    ▼
                                              128³ vessel mask
```

During training, a GT mask is also encoded to obtain the latent endpoint.
During inference, only image tokens and source noise are supplied to the model.

| Component | V8C configuration |
|---|---|
| Token representation | 8³ = 512 tokens, 1024 channels |
| Backbone | Four image/mask dual-stream blocks, hidden width 1024 |
| Cross-attention | 8 heads: 4 local, 2 middle-range, 2 global |
| Locality | Gaussian distance biases with σ = 1 and 3 token units; soft rather than hard masks |
| Position | Shared 3D patch-centre coordinates and 3D RoPE |
| Keys / values | Adapted deep image keys; equal shallow/deep image value blend |
| Flow | Gaussian source, velocity prediction, Beta(1.5, 1.5) training times |
| Token loss | Separately normalized foreground/background MSE, weights 4:1 |
| Decoder | Frozen weights, with gradients propagated to predicted tokens |
| Offline augmentation | 19,970 views; 20% of training draws, train parents only |
| Decoder loss schedule | BCE/Tversky/occupancy weights transition over steps 6k–10k |

This is the **velocity-prediction v8c** recipe. Later v9 endpoint-prediction
experiments and SCA/Router branches are outside this repository.

## Recorded research results

Historical OCTA evaluation: **296 volumes**, seed **404**, threshold **0.5**.
Values are macro averages over volumes. These results came from the original
research runs, not from this newly packaged trainer.

| Original arm | Depth / decoder schedule | NFE=1 Dice / clDice | NFE=2 Dice / clDice |
|---|---|---|---|
| B | 4 / fixed | 0.5536 / 0.7067 | 0.5494 / 0.6923 |
| **C — this project** | **4 / scheduled** | **0.5595 / 0.7052** | **0.5578 / 0.6978** |
| D | 8 / scheduled | 0.5410 / 0.7055 | 0.5338 / 0.6919 |

C improves Dice over B by **0.59 percentage points at NFE=1** and **0.84 at
NFE=2**. At NFE=1, clDice decreases slightly. Eight blocks did not improve this
experiment. A two-evaluation grid `[0, .75, 1]` obtained C Dice/clDice
**0.5618 / 0.6997**; this is an exploratory test-set comparison, not evidence
that the grid will generalize to a new dataset.

The aggregate values and original relative artifact paths are in
[results/historical_octa.json](results/historical_octa.json). No patient volumes,
case identifiers, or pretrained weights are bundled. This is a single-run
comparison without training-seed uncertainty estimates or a clinical claim.

## Training with your own artifacts

The full experiment needs external image/mask token caches, voxel masks, and a
compatible v8c initialization checkpoint. The cache convention is the same
frozen 3DINO encoder for images and masks, with positional embeddings zeroed,
image z-score normalization and no mask intensity normalization. These
artifacts are not downloaded automatically; see [DATA.md](docs/DATA.md).

```bash
python -m v8c.train --config configs/v8c.json \
  --manifest data/manifest.jsonl \
  --checkpoint weights/v8c_initialization.ckpt \
  --device cuda --output outputs/v8c

python -m v8c.evaluate --config configs/v8c.json \
  --manifest data/manifest.jsonl --checkpoint outputs/v8c/last.pt \
  --split val --steps 1 --device cuda --output outputs/val_nfe1.json

python -m v8c.evaluate --config configs/v8c.json \
  --manifest data/manifest.jsonl --checkpoint outputs/v8c/last.pt \
  --split val --steps 2 --jump 0.75 --device cuda \
  --output outputs/val_jump.json
```

The portable trainer starts a new optimizer, uses micro-batch 6 with accumulation
4 (effective batch 24), and records atomic final checkpoints. Real-data execution
requires a GPU with suitable memory; historical single-GPU training used 40 GB
cards. Use a smaller micro-batch and increase accumulation when necessary.
The packaged trainer is intentionally a single-device implementation: it does
not reproduce Lightning/DDP optimizer state, sample order, or validation hooks
from the original run. Training and evaluation are separate commands.

## What is verified

- Refactored backbone parameter names and nontrivial forward output match the
  source research backbone exactly in a reduced-size parity audit.
- Tests cover frozen-decoder gradient propagation, region weighting, spatial
  head biases, Euler evaluation count, loss scheduling and augmentation leakage.
- The synthetic CPU demo runs without encoder weights or medical data.
- A GitHub Actions workflow runs the CPU tests and demo.

Full medical training and the 296-volume results have **not** been rerun with
this packaged project. The cache/decoder and encoder conventions must match;
checkpoint shape compatibility alone does not establish that match.

## Repository layout

```text
src/v8c/       attention, backbone, decoder, objectives, data, train/evaluate/demo
configs/       explicit v8c recipe
tests/         CPU correctness checks
results/       aggregate historical results with provenance
docs/          architecture, data contract and interview preparation
.github/       CI workflow
```

## Attribution and licensing

The research workspace builds on [vesselFM](https://github.com/bwittmann/vesselFM).
This distribution retains GPL-3.0 in [LICENSE](LICENSE) and documents extracted
and refactored source in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
The externally obtained [3DINO encoder and weights](https://github.com/AICONSlab/3DINO)
have their own terms and are not redistributed or relicensed here. Dataset and
checkpoint rights also remain separate from this code license.
