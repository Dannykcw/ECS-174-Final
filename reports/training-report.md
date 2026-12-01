# Training report: crack-focused restoration

> **This file is a generated engineering artifact, not report prose.** The course AI policy
> allows AI for implementation only, so the 4-page PDF must be written by hand. Use this as a
> source of numbers, figures and findings — do not paste it.
>
> Generated 2026-11-30 from `notebooks/crack_focused_model.ipynb` and
> `notebooks/crack_focused_model_v2.ipynb`. Every number traces to a `test_summary.csv`,
> `test_results.csv` or per-epoch `*_history.json` under `reports/` and `reports/v2/`.

## What was run

Two models, same data, seed, batch size, learning rate and epoch budget — the only differences
are the loss and the output parameterisation.

| run | output | loss | best epoch kept |
|---|---|---|---|
| `plain` | `sigmoid(conv(x))` | `L1` over all pixels | 50 of 60 |
| `masked_residual` | `clamp(x + conv(x), 0, 1)`, final layer zero-init | `L1 + 5·L1(damaged pixels)` | 56 of 60 |

U-Net, `base=32`, 7.76M trainable parameters, Adam `lr=1e-4`, batch 16, 256px crops, seed 42,
mixed precision. 120 epochs total in **93 minutes** on one RTX 2080 Ti.

The zero-initialised residual matters: before any training the network output *is* the damaged
input, so it starts at the do-nothing baseline and never has to spend capacity learning to copy.

### Data

3,024 paintings (wikiart 2,000, kaggle 531, nga 500) → 10,840 damaged/clean/mask triplets at
256px, split **80/10/10 at the painting level**. No painting appears in more than one split, so
no crop of a test painting was ever seen in training.

Each patch draws `light`, `medium` or `heavy` (≈1/3 each) from `RECIPES` in
`src/augmentation.py`. `light` omits MissingPaint and Stains by design, so ~66% of patches carry
all seven damage types and ~34% carry five. Masks mark **localized** damage only — missing paint,
cracks, scratches, stains — because fading, yellowing and noise touch every pixel. Mean mask
coverage is **2.67%**.

**Training damage is synthesised per epoch**, seeded by `(SEED, epoch, image_id)`, so a model
never sees the same crack twice. Validation and test read the fixed materialised corpus, because a
moving evaluation set makes the curves meaningless.

## Results

1,080 test patches. PSNR and SSIM score the whole image; L1-inside-mask scores only the damaged
pixels.

| method | PSNR ↑ | SSIM ↑ | L1 all ↓ | **L1 inside mask ↓** | % of patches beaten vs identity (inside) |
|---|---|---|---|---|---|
| identity (do nothing) | 22.15 | 0.665 | 0.0731 | 0.1468 | — |
| median 5×5 | 21.02 | 0.586 | 0.0825 | 0.1378 | 87.5% |
| inpaint, **oracle mask** | 22.47 | 0.673 | 0.0713 | 0.0918 | 93.8% |
| `original` (20-epoch, old corpus) | 25.10 | 0.809 | 0.0473 | 0.1313 | 65.4% |
| `plain` | **28.22** | **0.865** | **0.0319** | 0.1005 | 84.9% |
| `masked_residual` | 28.12 | 0.853 | 0.0323 | **0.0451** | **100.0%** |

Four things worth stating:

**It beats the do-nothing baseline inside the mask on every single test patch.** 1,080 of 1,080.
The worst patch still improves by 0.0069; the mean reduction is 0.1018. `plain` is *worse than
doing nothing* on 163 patches (15.1%).

**It beats an oracle.** `inpaint (oracle mask)` is OpenCV Telea **given the true damage mask** —
privileged information our model does not get. It scores 0.0918 inside the mask; `masked_residual`
scores **0.0451**, 51% better, while having to infer where the damage is.

**The trade is nearly free.** `plain` wins on whole-image metrics by ~0.3% (PSNR 28.22 vs 28.12,
SSIM 0.865 vs 0.853). That buys 55% lower error where the damage actually is.

**A single metric misleads.** `median 5×5` is *worse than doing nothing* on PSNR, SSIM and overall
L1, yet improves inside the mask on 87.5% of patches — it blurs thin cracks away and destroys
everything else. Any claim resting on one number is fragile.

### By damage severity

L1 inside mask (lower better):

| recipe | identity | median | oracle inpaint | original | plain | masked_residual |
|---|---|---|---|---|---|---|
| light | 0.1173 | 0.1039 | 0.0645 | 0.1254 | 0.1102 | **0.0338** |
| medium | 0.1509 | 0.1435 | 0.0920 | 0.1103 | 0.0955 | **0.0453** |
| heavy | 0.1769 | 0.1709 | 0.1236 | 0.1619 | 0.0949 | **0.0579** |

PSNR (higher better):

| recipe | identity | original | plain | masked_residual |
|---|---|---|---|---|
| light | 26.69 | 26.43 | **31.73** | 30.94 |
| medium | 21.55 | 27.50 | 27.96 | 27.91 |
| heavy | 17.51 | 20.81 | 24.39 | **25.04** |

The split is informative. `plain` is better on **light** damage by whole-image PSNR (31.73 vs
30.94) and `masked_residual` is better on **heavy** (25.04 vs 24.39) — the mask weighting pays off
exactly where there is damage worth repairing, and costs a little sharpness where there is not.

On light damage `plain` barely improves the damaged pixels at all: 0.1173 → 0.1102, **6%**. With
mild cracks contributing almost nothing to an unweighted average, the optimizer has no incentive
to touch them. `masked_residual` gets 0.0338, a **71%** reduction.

### By source collection

PSNR: kaggle 21.55 → 27.71, nga 22.75 → 28.79, wikiart 22.05 → 27.97 (`masked_residual`). Gains
are uniform, so this is not a domain artifact of one collection.

### Where each model fails

| method | worse than identity, PSNR | worse than identity, inside mask |
|---|---|---|
| `original` | 195/1080 (18.1%) | 374/1080 (34.6%) |
| `plain` | 10/1080 (0.9%) | 163/1080 (15.1%) |
| `masked_residual` | 27/1080 (2.5%) | **0/1080 (0.0%)** |
| median 5×5 | 629/1080 (58.2%) | 135/1080 (12.5%) |
| oracle inpaint | 91/1080 (8.4%) | 67/1080 (6.2%) |

`masked_residual` is worse on whole-image PSNR for 27 patches while never being worse inside the
mask — consistent with it trading a little global fidelity for local repair.

## v2: detect, then repair

A second notebook adds a **gated** architecture with a segmentation head that predicts the damage
map, plus an **edge-preservation** loss term on real edges outside the damage, and optional Sobel
and SSIM terms. Three experiments, 60 epochs each, same seed, schedule and corpus as above:

| run | arch | seg | grad | ssim | isolates |
|---|---|---|---|---|---|
| `v2_gated` | gated | 1.0 | — | — | gating + damage detection |
| `v2_ungated` | residual | — | — | — | the edge loss **without** gating |
| `v2_gated_sharp` | gated | 1.0 | 1.0 | 0.5 | the sharpness terms |

### Results

This table re-scores **every** model, old and new, under one set of metrics, so it supersedes the
earlier table for cross-model comparison. Note its "L1 inside damage" uses a dilated mask and is
therefore not numerically identical to the "L1 inside mask" column above.

| method | PSNR ↑ | SSIM ↑ | L1 inside damage ↓ | L1 real edges ↓ | L1 undamaged ↓ | sharpness (1 = clean) |
|---|---|---|---|---|---|---|
| identity | 22.15 | 0.665 | 0.1279 | 0.0664 | 0.0706 | 0.899 |
| median 5×5 | 21.02 | 0.586 | 0.1242 | 0.0809 | 0.0804 | 0.451 |
| inpaint, oracle mask | 22.47 | 0.673 | 0.0904 | 0.0664 | 0.0706 | 0.858 |
| `original` | 25.10 | 0.809 | 0.1091 | 0.0444 | 0.0441 | 1.029 |
| `v1` (masked_residual) | 28.12 | 0.853 | 0.0419 | 0.0360 | 0.0318 | 0.907 |
| `v2_gated` | 27.41 | 0.727 | 0.0438 | 0.0377 | 0.0359 | 0.960 |
| **`v2_ungated`** | **29.57** | **0.877** | 0.0429 | **0.0283** | **0.0264** | 0.957 |
| `v2_gated_sharp` | 28.75 | 0.849 | **0.0418** | 0.0323 | 0.0300 | 0.896 |

**`v2_ungated` is the best model.** Top PSNR, SSIM, real-edge error and undamaged-region error:
**+1.45 dB** and **21% better on edges** than v1 — and it is the simplest of the three v2 variants.

### The gating is a regression, and the ablation shows why that claim is safe

`v2_gated` is the weakest v2 variant — 27.41 dB and SSIM **0.727**, *below* v1's 0.853 — while its
segmentation head locates damage perfectly competently: **precision 0.830, recall 0.812, IoU 0.701**.
So detection is not the problem. The gate multiplies the predicted correction by that mask, so every
detection error reaches the output directly, and at `base=32` the head competes with the restoration
task for capacity.

`v2_ungated` is the control that makes this conclusive: it keeps v2's edge-preservation loss and
drops the gating, and it wins. **What v2 actually buys is the loss term, not the architecture it was
designed around.** This is the ablation doing its job — without `v2_ungated` the obvious reading
would have been "v2 beats v1, so gating works."

### The sharpness terms half-work

`v2_gated_sharp` recovers most of the SSIM the gating costs (0.727 → **0.849**) and takes the best
inside-damage score (0.0418). But its global sharpness is **0.896** against plain `v2_gated`'s
**0.960** — *softer*, the opposite of the terms' intent. The SSIM term appears to reward smoothing.
Worth reporting precisely because it is counterintuitive.

### v1's softness is confirmed and fixed

Sharpness is output/clean gradient energy, where 1.0 is as sharp as the original. v1 sits at
**0.907**; `v2_ungated` reaches **0.957**. The limitation identified in v1 is largely resolved.

### A caution: the two metrics disagree on full paintings

Scored on 18 whole paintings (`data/eval/gallery-v2/`), mean L1 inside the mask is **v1 0.0652**,
`v2_ungated` 0.0715, `v2_gated_sharp` 0.0723, `v2_gated` 0.0731 — v1 wins. That metric scores only
damaged pixels, the one axis where v1 was already strong, and ignores the edge, undamaged-region and
sharpness advantages where `v2_ungated` wins decisively. Visually `v2_ungated` is clearly closer to
truth: on the Botticelli panel v1 renders the stone arch grey-blue while `v2_ungated` gets it brown,
matching the target. Lead with `v2_ungated`, and state honestly that v1 edges it on the mask-only
measure.

## Qualitative findings

Verified by inspecting full paintings (`data/eval/compare/`, panels
`damaged | plain | masked_residual | clean | mask`).

**`plain` does not inpaint — it colour-corrects.** On a heavily damaged portrait it turned white
missing-paint blobs **black**, which collapses the L1 error inside the mask because the target is
dark, while leaving the damage just as visible. It also hallucinated black dots in undamaged
regions. On a lightly damaged portrait it left the scratch across the subject's cheek entirely
untouched.

**`masked_residual` genuinely reconstructs.** On the same portrait the blobs are *gone*, filled
consistently with the surrounding paint, with no dark artifacts; the cheek scratch is removed and
the face cleanly rebuilt.

**The inside-mask metric alone cannot tell these apart.** Filling a hole with the local mean colour
scores almost as well as true reconstruction. The metric needed images to interpret it. A
texture-sensitive measure — SSIM restricted to the mask — would separate them numerically and is
the obvious next step.

**Cost: `masked_residual` output is softer.** Canvas texture and fine detail are flattened, which
is most of its 0.3% whole-image deficit. A perceptual or adversarial term is the standard remedy.

## Diagnostics

**No overfitting; the model is not data-limited.** The same checkpoint scored L1 **0.02854** on a
320-crop training sample and **0.02939** on validation — within 3%, and 0.0997 vs 0.1036 inside the
mask. It fits unseen data as poorly as data it trained on, so more source images would not have
closed the crack gap. The architecture and objective were the bottleneck, which is what
`masked_residual` changes.

**More epochs buy little, for `plain`.** On the previous corpus, best val L1 over epochs 1–20 was
0.03057 against 0.02857 over 41–60 — **6.5%** for triple the budget; inside the mask 0.10563 →
0.10280, **2.7%** across forty extra epochs.

**`masked_residual` had not converged at 60.** Its best validation epoch was **56 of 60**, and over
the last ten epochs val L1 was still falling 1.7% and inside-mask error 2.4% per five epochs. A
longer schedule is the cheapest remaining improvement.

## Limitations

**All damage is synthetic.** Training, validation and test damage is generated by
`src/augmentation.py`. Real craquelure, flaking and overpaint differ in statistics. Analysis
point 8 in the notebook runs both models on genuine damaged photographs from the Kaggle set; there
is no ground truth, so it is qualitative only.

**Kaggle's real before/after pairs are unusable as supervision**, measured rather than assumed: of
102 name-matched pairs, **0 share dimensions**, median L1 between them is 0.1357 (versus a 0.0706
identity baseline on the synthetic corpus), 21 pairs are probably different paintings by perceptual
hash, and after ECC affine registration only 15 fall below 0.0706. They are different photographs
under different lighting, not registered pairs. This is consistent with the project's own audit,
which certifies no aligned supervised pairs.

**The damage mask is an input to evaluation, not to the model.** `masked_residual` uses masks only
to weight the training loss; at inference it is given none. The oracle inpainting baseline *is*
given one, which is what makes beating it meaningful.

**Softness.** See the qualitative section — no high-frequency fidelity term is used.

**The models are scale-specific**, which is the dominant full-painting artifact and was initially
mis-attributed to tile boundaries. Damage geometry in `src/augmentation.py` scales with image size
(`width = max(1, round(scale / 128))` for scratches), so a 1280px painting gets **8–10px** strokes
against the **2px** seen in 256px training crops. Rendered at native size, both models degrade and
on the largest paintings do worse than doing nothing. Normalising paintings to a ~320px short side,
so strokes are ~2px, removes the effect entirely: over the same 18 paintings, mean L1 inside the
mask goes identity 0.1529 → plain 0.1124 → v1 0.0652, with no regressions. Real craquelure is a few
pixels wide regardless of scan resolution, so a deployed system needs multi-scale training or a
fixed working resolution. Evidence: `data/eval/gallery/01-full-paintings/` versus
`02-full-oversized/`.

## Figures

In `reports/figures/` (v1) and `reports/figures-v2/` (v2), produced by the notebooks:

| file | what it shows |
|---|---|
| `fig_training_curves.png` | train/val loss per model, plus val L1 inside and outside the mask against the identity baseline |
| `fig_per_patch_vs_baseline.png` | per-patch scatter against identity — whether gains are consistent or driven by a few patches |
| `fig_by_condition.png` | performance across each damage type's severity quartiles, damaged area, and source collection |
| `fig_examples.png` | before/after on the most severely cracked patches, with an "edit" row showing *where* the model changed the image |
| `fig_failures_mask.png` | worst patches by inside-mask error against identity |
| `fig_failures_psnr.png` | worst patches by PSNR drop against identity |
| `fig_real_damage.png` | both models on genuinely damaged paintings (no ground truth) |
| `figures-v2/fig_damage_detection.png` | how well `v2_gated` *finds* the damage (precision/recall/IoU) |
| `figures-v2/fig_fix_vs_preserve.png` | repairing damage vs preserving real lines, per patch |
| `figures-v2/fig_failures_edges.png` | worst patches for edge preservation |

## Reproduction

```sh
make venv
make data                      # wikiart + nga downloads, then splits
make damage RECIPES=light,medium,heavy
python -m nbclient notebooks/crack_focused_model.ipynb      # plain, masked_residual (v1)
python -m nbclient notebooks/crack_focused_model_v2.ipynb   # the three v2 variants
```

Settings live in the notebook's first code cell. `EPOCHS = 60`, `RESUME = True`; raise `EPOCHS`
and re-run to extend a finished run rather than restart it — `<name>_last.pt` carries the model,
optimizer and AMP scaler state, so training continues on the same trajectory instead of silently
restarting Adam.

Artifacts: `checkpoints/crack_focused/{plain,masked_residual}.pt` (best weights),
`*_last.pt` (resumable state), `*_history.json` (per-epoch train/val loss and the inside/outside
mask split), `test_results.csv` (per-patch, per-method), `test_summary.csv`, and
`crack_focused_model.executed.ipynb` with every output inline.
