# Repository upload

Upload this directory as the repository root, rather than the surrounding
research workspace. `.gitignore` excludes data, model weights and generated runs.

Repository: [shallow-yin/vesselflow](https://github.com/shallow-yin/vesselflow).
Suggested description: `Dual-stream flow matching for 3D vessel segmentation: spatial attention, frozen latent decoder, and reproducible research tooling.`

Suggested GitHub topics: `pytorch`, `flow-matching`, `3d-segmentation`,
`medical-imaging`, `transformer`, `reproducible-research`.

The paper-style project page lives in `docs/index.html`. GitHub Pages serves
the `docs` directory from the repository default branch. Quantitative and method
figures can be regenerated with `python scripts/make_paper_figures.py` (requires
matplotlib); medical example figures additionally require external local arrays.

After pushing, inspect the Actions tab for the CPU check result. The first CI
execution will independently test installation, tests, and the synthetic demo
on Linux. Keep the architecture/data/experimental limitations with the public
repository so readers can distinguish packaged code, external assets,
and historical evidence.
