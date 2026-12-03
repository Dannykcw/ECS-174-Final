# Frozen 224×224 ArtGAN comparison

This folder contains the data for the report's six-method results table and the two-patch comparison figure. The recorded run evaluated 1,080 held-out synthetic patches. Every method received the same center crop (`[16:240, 16:240]`) of each 256×256 input; the clean reference and evaluation mask were cropped identically. There was no resizing. Telea was given the ground-truth mask; PRM and ArtGAN were not. The ArtGAN checkpoint was evaluated as released, and neither PRM checkpoint was fine-tuned for this benchmark. These are not results on raw Kaggle before/after pairs.

| Report item | Artifact |
| --- | --- |
| Results table | [`synthetic_test/summary.csv`](synthetic_test/summary.csv) |
| Per-patch scores and metric counts | [`per_patch.csv`](synthetic_test/per_patch.csv), [`metric_counts.csv`](synthetic_test/metric_counts.csv) |
| Crop, noise seed, manifest and checkpoint hashes | [`synthetic_test/run.json`](synthetic_test/run.json) |
| Comparison figure | [`restoration_comparison.png`](restoration_comparison.png), assembled from the four panels each for `0004` and `1062` in [`gallery-224/`](synthetic_test/gallery-224/) |

The original run metadata is preserved; its notebook path is historical. A new run records the current checkout's notebook hash. The runner uses the model, dataset, metrics and classical baselines from `notebooks/crack_focused_model_v2.ipynb`, not its training loop. The separate 256×256 PRM experiment is in `reports/v2/`.

## Reproduce

Run from the project root. Use the project's Python dependencies (`requirements.txt` for macOS or `requirements-linux.txt` for Linux); the benchmark uses PyTorch, NumPy, pandas, Pillow, Matplotlib and OpenCV. Keep the existing `data/damaged/manifest.csv`, synthetic test triplets, and the two PRM checkpoints from this repository. You do not need Kaggle credentials to evaluate the checked-in synthetic test data.

The benchmark imports the released generator from [Adhikary et al.'s ArtGAN repository](https://github.com/namas191297/artgan) ([paper](https://doi.org/10.1109/ICACI52617.2021.9435888)). Clone it separately; the runner checks the commit and the released checkpoint's SHA-256. It does not download weights or retrain the models.

```bash
git clone https://github.com/namas191297/artgan.git ../artgan-release
git -C ../artgan-release checkout --detach 14020215bf097eea887045fc53f7b0f524b25d3b

# Smoke test: score two patches and export their panels.
python -B scripts/benchmark_artgan.py --artgan-repo ../artgan-release \
  --indices 4 1062 --output runs/artgan-examples

# Recompute the full table in a new directory.
python -B scripts/benchmark_artgan.py --artgan-repo ../artgan-release \
  --output runs/artgan-full-224

# Assemble the figure from the archived panels (or use --gallery runs/artgan-examples).
python -B scripts/make_restoration_comparison.py \
  --gallery reports/artgan-comparison/synthetic_test/gallery-224 \
  --output runs/artgan-examples/restoration_comparison.png
```

Use new output paths so the recorded results aren't overwritten. Small numeric differences are possible across PyTorch devices and versions.
