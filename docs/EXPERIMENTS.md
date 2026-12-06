# Historical results and reproduction boundaries

The experiment name **C** is defined by the original `run_v8_aug20k_bcd.sh`:
four blocks, a 6k–10k decoder-loss schedule, Beta(1.5,1.5) training times,
region-weighted token loss, and a 20% mixture of offline augmented draws.
B is four blocks with fixed decoder loss. D is eight blocks with the schedule.

All three original arms initialized model weights from the same 13,500-step
v8 SFT checkpoint, reset optimizer/trainer state, and ran another 13,000 steps
at learning rate 5e-5 with effective batch 24. The C source checkpoint is
`rae_v8_aug20k_C_1130-2342_last.ckpt`. That basename identifies the experiment;
the checkpoint is not bundled.

`results/historical_octa.json` contains aggregate records extracted directly
from the original B/C/D JSON reports. Each record includes arm, inference case,
NFE, sample count, threshold, seed and a relative source artifact path. Case
IDs, server addresses, absolute filesystem paths and individual sample rows
were excluded from the public package.

The recorded OCTA evaluation has 296 volumes. Uniform NFE=1 and NFE=2 both use
threshold .5. The separately recorded dense-jump case uses two Euler updates
on `[0,.75,1]`. The README does not combine tuned thresholds with fixed-threshold
rows or mix these OCTA results with the 36-case development set.

These experiments are retrospective and include exploration on the OCTA test
set. A single training run per arm does not quantify seed uncertainty. The
reported elapsed times are present in the original reports but are not used as
hardware-independent speed claims. This project does not claim a clinical
validation, a complete segmentation benchmark, or a publication acceptance.

## Packaged implementation audit

The local extraction used a full source snapshot of `token_dit.py`. Attention,
decoder and task-loss primitives are extracted from it. The four-block
backbone is refactored to remove experimental inheritance. A one-time audit
strictly loaded the source model's state dictionary into the refactored model,
randomized the normally zero output head and checked exact forward equality
for two time values. This tests behavior beyond a trivially zero output.

The new trainer uses explicit manifests and random raw/augmented draws instead
of the historical Lightning/DDP loader. It preserves the method and recipe,
but is not a byte-for-byte recreation of the original execution. CI covers
CPU tests and a synthetic integration run; real-data training and the historical
296-case evaluation have not been rerun with this package.
