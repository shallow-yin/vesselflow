# Architecture and implementation decisions

## Flow objective

Let `I = E(image)`, `m = E(mask)`, and `z ~ N(0,1)`. V8C constructs
`x_t = (1-t)z + t m`, samples `t ~ Beta(1.5,1.5)`, and regresses velocity
`v_target = m-z`. The endpoint used for segmentation supervision is
`m_hat = x_t + (1-t)v_theta(x_t,I,t)`.

An 8³ max-pooled mask indicates whether each token-sized block contains any
foreground. The token MSE is averaged separately within foreground and background
for each sample, then combined with weights 4 and 1. Absent regions are excluded
from the denominator. This differs from multiplying every foreground-token
error by four and averaging over all tokens.

## One dual-stream block

1. Update the image stream with a time-conditioned self-attention/MLP block.
2. Adapt the deep image representation for K only.
3. Form V as `0.5 * image_base + 0.5 * image_deep`.
4. Normalize/time-modulate the incoming mask state.
5. In parallel, compute mask self-attention, mask MLP and image cross-attention.
6. Add the three updates to the incoming mask state.

The mask updates use unit residual multipliers. The image block retains its
learned AdaLN gates. Thus "ungated v8" does not mean every gate in the entire
architecture is removed. `model.py` keeps original state-dictionary parameter
names while removing the v1–v7 inheritance chain.

## Position and head roles

Token flattening order is `(z,y,x)`, with x varying fastest. For a 128³ volume
and 8³ grid, patch-centre positions are 8,24,…,120 on each axis. Image and mask
tokens use the same encoder/grid, so they use the same coordinates. No CNN
position correction is applied.

RoPE uses voxel coordinates. Gaussian attention biases use token-grid coordinates:
`bias(q,k) = -||p_q-p_k||² / (2σ²)`. Four heads use σ=1, two use σ=3 and two
have zero distance bias. All heads can read every token; "local" refers to a
soft preference. QK normalization is disabled in the v8c recipe.

## Frozen decoder and scheduled loss

`Token3DDecoder` reshapes tokens to an 8³ grid, projects to 320 channels and
upsamples through 256,128,64,32 channels to 128³ logits. Its weights are frozen,
but its forward pass must retain the graph when training the DiT. Wrapping it
in `no_grad()` would silently remove task-loss gradients from the DiT.

| Weight | Before 6k | At/after 10k |
|---|---:|---:|
| Token MSE | 1.0 | 1.0 |
| Soft Dice | .30 | .30 |
| Soft clDice | .20 | .20 |
| Weighted BCE | .20 | .15 |
| Tversky | .30 | .25 |
| Patch occupancy | 1.00 | .10 |

The last three weights interpolate linearly between steps 6k and 10k. Decoder
loss runs every second optimizer step. BCE positive weighting is per sample,
capped at 4; Tversky uses FP coefficient .7 and FN coefficient .3. Soft clDice
uses six skeleton iterations. Occupancy compares average probabilities and
average GT mask over 16³ blocks, whereas token-region weighting uses presence.

## Inference and reproducibility limits

Euler integration calls the backbone once per step. Default NFE=1 goes directly
from t=0 to t=1; dense-jump NFE=2 uses `[0,.75,1]`. Evaluation seeds source noise
from sample identity, so changing NFE does not change that case's initial noise.
The packaged sample-ID hashing convention is explicit but is not asserted to
match every historical evaluation script's byte-level RNG behavior.

Extracted primitives were copied from a source snapshot; the smaller backbone
was checked against its original class with strict weight loading and exact
nonzero-head forward equivalence. Portable training orchestration is new code,
so historical numerical reproducibility still requires the original data,
initialization and execution settings.
