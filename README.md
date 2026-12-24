# `vesuvius_depth_order_toolkit`

Standalone pre-flight CLI (`check_depth_order.py`) plus an `.ome.zarr` 24-layer crop extractor (`extract_zarr_crop.py`) that detect whether a surface-volume layer stack needs `--reverse` (`reverse=True`) before running full-surface GPU inference.

## Why This Exists
When running pretrained 2.5D ink-detection models such as `ink-8um-v8in` on `PHerc. 1447` windings (`w058`, `w060`, `w062`), the default layer order (`reverse_layers: false`) silently degrades or flips predictions against both reference outputs and ground-truth labels.

`check_depth_order.py` tests `reverse=False` vs. `reverse=True` on a single auto-selected `256x256` crop in **~20 seconds**, reports `MAE_ref`, `r_ref`, `r_gt`, and pixel quantiles, and prints a clear recommendation—or `inconclusive` when no reference/GT is supplied.

## Verified Benchmark (`ink-8um-v8in`)

| Scroll / Winding | Format | Strategy | `reverse=False` (`r_ref` / `r_gt` / `MAE_ref`) | `reverse=True` (`r_ref` / `r_gt` / `MAE_ref`) | Full-Surface Reproduction | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`PHerc. 1447` `w058`** | 2D `layers/` | `dense_mask>=0.90+mixed_gt~0.35` | `+0.06165` / `+0.06135` / `0.15447` | `+0.90878` / `+0.68593` / `0.05008` | `r_v8=+0.99996`, `MAE=0.00195`, `F1=0.6386 @ 0.40` | **Use `--reverse`** (`delta_r_ref=+0.84712`) |
| **`PHerc. 1447` `w060`** | 2D `layers/` | `dense_mask>=0.90+mixed_gt~0.35` | `+0.02030` / `+0.22915` / `0.10843` | `+0.92196` / `+0.60646` / `0.02913` | `r_v8=+0.99994`, `MAE=0.00196`, `F1=0.6044 @ 0.30` | **Use `--reverse`** (`delta_r_ref=+0.90166`) |
| **`PHerc. 1447` `w062`** | 2D `layers/` | `auto+max_ref_var` *(ref-only)* | `+0.35914` / `n/a` / `0.18354` | `+0.90087` / `n/a` / `0.04462` | *Crop-verified only* | **Use `--reverse`** (`delta_r_ref=+0.54173`) |
| **`PHerc. 0139`** *(cos, lvl 4)* | `.ome.zarr` -> PNG | `center_fallback` *(unsupervised)* | `n/a` (`p50=0.1458, p95=0.1643, max=0.1891`) | `n/a` (`p50=0.1527, p95=0.1815, max=0.2464`) | *n/a (scale=16 cos volume)* | **`inconclusive`** *(pipeline verified)* |

## Usage

### 1. With reference, ground truth, and mask (`w058` / `w060`)
python check_depth_order.py --model-dir /path/to/models/ink-8um-v8in --layers /path/to/surface/layers --ref /path/to/surface/predictions/v8in.png --gt /path/to/surface/labels/inklabels.png --mask /path/to/surface/labels/mask.png

### 2. Reference-only mode (no `labels/` directory required, e.g., `w062`)
python check_depth_order.py --model-dir /path/to/models/ink-8um-v8in --layers /path/to/surface/layers --ref /path/to/surface/predictions/v8in.png

### 3. Extract a 24-layer crop from an `.ome.zarr` volume (`extract_zarr_crop.py`)
python extract_zarr_crop.py --zarr /path/to/volume.ome.zarr --out-dir /path/to/probe/layers --depth 24 --crop-size 256
python check_depth_order.py --model-dir /path/to/models/ink-8um-v8in --layers /path/to/probe/layers --crop-size 256 --stride 21 --batch-size 16 --depth 24 --clip-max 200

## Key CLI Options
- `check_depth_order.py`: `--crop-size` (256), `--stride` (21), `--batch-size` (16), `--depth` (24), `--clip-max` (200), `--min-mask-frac` (0.90), `--target-gt-frac` (0.35). `--ref`, `--gt`, and `--mask` are optional; omitting `--ref`/`--gt` triggers an unsupervised quantile check that safely reports `inconclusive`.
- `extract_zarr_crop.py`: `--zarr`, `--out-dir`, `--level` (default `0`, falls back to highest available level with a warning if default is absent), `--depth` (24), `--crop-size` (256), optional `--z0`/`--y0`/`--x0` (otherwise uses bounded-RAM auto high-variance selection), `--channel` (0).

## Current Scope & Next Steps
- Verified end to end on 2D `layers/` stacks (`PHerc. 1447` `w058`, `w060`, `w062`) and `.ome.zarr` extraction pipeline (`PHerc. 0139` level-4 `_cos` volume) with zero hardcoded paths.
- Local `PHerc. 0139` data lacks a flattened 8-9 um CT surface volume; next cross-scroll validation target is an 8-9 um surface-volume `.zarr` (e.g., `PHerc. 0139` CT surface or a `herculaneum-stacks` `tifxyz`-sampled segment).
