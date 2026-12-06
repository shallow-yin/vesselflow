# Source attribution and external artifacts

This repository is a locally extracted and refactored research project from a
workspace based on [vesselFM](https://github.com/bwittmann/vesselFM), whose code
license is GPL-3.0. The GPL license text from that workspace is retained in
`LICENSE`. Existing upstream copyright and license rights remain with their
respective holders. This package is not an official upstream release.

`src/v8c/attention.py`, `decoder.py`, and `losses.py` contain extracted primitives
from the research workspace's `vesselfm/RAE/token_dit.py`. `model.py` refactors
the v8 dual-stream implementation while retaining checkpoint parameter names.
The portable manifest, demo, training/evaluation commands and documentation
were added during project packaging. A source-snapshot digest is recorded in
`results/source_provenance.json`.

External [3DINO code and weights](https://github.com/AICONSlab/3DINO) are not
included. Their upstream license is separate from GPL code in this package;
consult the upstream repository for permitted uses. Precomputed encoder tokens,
reconstruction decoder weights and FM initialization checkpoints must be obtained
separately with appropriate rights. This repository does not grant rights to
those artifacts or to medical datasets.

The result JSON contains aggregate historical experiment measurements and
relative source filenames. No original medical images, masks, patient metadata,
per-case IDs or trained model tensors are included in the repository.
