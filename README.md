<div align="center">

# VesselFlow

### Image-Conditioned Flow Matching for 3D Vessel Segmentation

**Dual-stream latent generation · Spatial attention · Two-step inference**

[Project page](https://shallow-yin.github.io/vesselflow/) · [Results](#results) · [Method](#method) · [Code](#getting-started)

</div>

![Vascular anatomy across OCTA and MSD8](docs/assets/vascular-context.png)

<p align="center"><sub>OCTA microvascular slab and MSD8 hepatic vessel projection. Both panels show ground-truth anatomy references.</sub></p>

VesselFlow learns an image-conditioned velocity field over frozen 3DINO mask
representations. A four-block dual-stream Transformer combines global context
with spatially biased image attention, while a frozen volumetric decoder maps
generated tokens back to a 3D vessel mask. The V8C configuration studies
low-evaluation-count inference with foreground-aware supervision and a
scheduled voxel-space objective.

## Results

Scores are percentages. The published vesselFM reference is its **zero-shot**
configuration. Local V8C uses threshold **0.5**, seed **404**, with **296 cases
per dataset**. All rows below use two model evaluations (NFE=2) for V8C.

| Dataset | Method / sampling | Dice ↑ | clDice ↑ | Δ Dice¹ | Δ clDice¹ |
|:--|:--|--:|--:|--:|--:|
| OCTA | vesselFM · paper zero-shot | 46.94 | 67.07 | — | — |
| OCTA | VesselFlow · uniform | 55.78 | 69.78 | +8.84 | +2.71 |
| **OCTA** | **VesselFlow · Dense-Jump** | **56.18** | **69.97** | **+9.24** | **+2.90** |
| MSD8 | vesselFM · paper zero-shot | 29.69 | 36.14 | — | — |
| **MSD8** | **VesselFlow · uniform** | **30.75** | **42.07** | **+1.06** | **+5.93** |

![Two-dataset Dice and clDice comparison](docs/assets/results.png)

**Dense-Jump** uses the grid `[0, 0.75, 1]` instead of uniform `[0, 0.5, 1]`.
On OCTA it increases Dice from 55.78 to **56.18** at the same NFE=2. The
quantitative figure above uses uniform sampling on both datasets; the additional
Dense-Jump result is reported separately. An MSD8 Dense-Jump result is not
available in the archived records.

¹ Differences are percentage points relative to [vesselFM, CVPR 2025, Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Wittmann_vesselFM_A_Foundation_Model_for_Universal_3D_Blood_Vessel_Segmentation_CVPR_2025_paper.pdf#page=6).
This is a **reported-reference comparison across studies**, not a matched
baseline rerun. Equivalent splits, preprocessing and metric aggregation have
not been established. [Source data](results/two_dataset_comparison.json) · [Experimental details](docs/EXPERIMENTS.md)

### Qualitative example

![CT input, ground truth, and VesselFlow prediction](docs/assets/qualitative.png)

An MSD8 hepatic ROI from a case near the median single-step Dice. The slice is
selected by median nonzero GT area; all panels share the GT bounding-box crop
plus a fixed margin. This **NFE=1** example is separate from the NFE=2 table.
Off-target predictions outside the crop are not shown. No baseline prediction
is implied by the figure.

## Method

![VesselFlow architecture](docs/assets/method.png)

**Separate representation and transport.** Images and masks share a frozen
3DINO token grid. Gaussian noise is transported to a mask representation,
conditioned on image tokens, and decoded into a 128³ segmentation.

**Retrieve image evidence at multiple spatial scales.** Four local, two
middle-range and two global cross-attention heads use 3D RoPE and soft Gaussian
distance biases. Keys come from adapted deep image features; values blend
shallow and deep features in equal proportions.

**Supervise latent fidelity and segmentation.** Foreground/background token
errors are normalized separately and weighted 4:1. Dice and soft clDice remain
active while BCE, Tversky and occupancy weights transition over steps 6k–10k.
Decoder weights stay frozen while task gradients reach the DiT.
[Architecture and equations](docs/ARCHITECTURE.md)

### Within-project ablation

| OCTA arm | Blocks | Decoder objective | NFE=2 Dice | NFE=2 clDice |
|:--|:--:|:--|--:|--:|
| B | 4 | Fixed | 54.94 | 69.23 |
| **C · V8C** | **4** | **Scheduled** | **55.78** | **69.78** |
| D | 8 | Scheduled | 53.38 | 69.19 |

These B/C/D comparisons share the local evaluation protocol. More depth did
not improve this experiment. [Full aggregate records](results/historical_octa.json)

## Getting started

```bash
git clone https://github.com/shallow-yin/vesselflow.git
cd vesselflow
python -m pip install -e .
python -m v8c.demo --steps 8 --output outputs/demo
python -m unittest discover -s tests -v
```

The CPU demo uses synthetic tubes and toy representations. Full medical
training requires external compatible caches, masks and initialization weights.

```bash
python -m v8c.train --config configs/v8c.json \
  --manifest data/manifest.jsonl --checkpoint weights/initialization.ckpt \
  --device cuda --output outputs/v8c
python -m v8c.evaluate --config configs/v8c.json \
  --manifest data/manifest.jsonl --checkpoint outputs/v8c/last.pt \
  --split val --steps 2 --device cuda --output outputs/val.json
```

[Data preparation](docs/DATA.md) · [Reproduction boundaries](docs/EXPERIMENTS.md) ·
[Figure generation](scripts/make_paper_figures.py) · [Source provenance](results/source_provenance.json)

## Acknowledgments

This independent research extension builds on [vesselFM](https://github.com/bwittmann/vesselFM)
and external [3DINO](https://github.com/AICONSlab/3DINO) representations.
Attribution and external artifact terms are documented in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Code: [GPL-3.0](LICENSE).
