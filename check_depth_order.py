#!/usr/bin/env python3
"""Fast depth-order diagnostic CLI for 3D ink-detection surface stacks.

Checks whether a surface volume should be inferred with default layer order
(`reverse=False`) or reversed layer order (`--reverse` / `reverse=True`) on a
single high-information crop before launching a full-surface pass.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose whether a surface stack requires --reverse by comparing "
            "reverse=False vs. reverse=True on a dense masked crop."
        )
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to pretrained model directory containing ink8um.py and weights.",
    )
    parser.add_argument(
        "--layers",
        required=True,
        help="Path to directory of surface-volume layer images (e.g., layers/).",
    )
    parser.add_argument(
        "--ref",
        default=None,
        help="Optional reference prediction image (e.g., predictions/v8in.png).",
    )
    parser.add_argument(
        "--gt",
        default=None,
        help="Optional ground-truth inklabels image (e.g., labels/inklabels.png).",
    )
    parser.add_argument(
        "--mask",
        default=None,
        help="Optional valid-surface binary mask image (e.g., labels/mask.png).",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=256,
        help="Square crop size in pixels (default: 256).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=21,
        help="Sliding-window inference stride passed to predict_stack (default: 21).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inference batch size passed to predict_stack (default: 16).",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=24,
        help="Number of layers to read from --layers (default: 24).",
    )
    parser.add_argument(
        "--clip-max",
        type=int,
        default=200,
        help="Upper intensity clip passed to read_stack (default: 200).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers passed to predict_stack (default: 0).",
    )
    parser.add_argument(
        "--min-mask-frac",
        type=float,
        default=0.90,
        help="Preferred minimum valid mask coverage for auto-crop (default: 0.90).",
    )
    parser.add_argument(
        "--target-gt-frac",
        type=float,
        default=0.35,
        help="Target ink fraction in crop when --gt is provided (default: 0.35).",
    )
    return parser.parse_args()


def load_gray_unit(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)


def load_mask_bool(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) > 0


def infer_canvas_hw(
    layers_dir: Path,
    mask: np.ndarray | None,
    gt: np.ndarray | None,
    ref: np.ndarray | None,
) -> tuple[int, int]:
    for arr in (mask, gt, ref):
        if arr is not None:
            return int(arr.shape[0]), int(arr.shape[1])
    candidates = sorted(
        p for p in layers_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not candidates:
        raise FileNotFoundError(f"No layer image files found in {layers_dir}")
    with Image.open(candidates[0]) as im:
        w, h = im.size
    return int(h), int(w)


def _integral(arr: np.ndarray) -> np.ndarray:
    padded = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    padded[1:, 1:] = np.cumsum(np.cumsum(arr.astype(np.float64), axis=0), axis=1)
    return padded


def _window_sum(integ: np.ndarray, y0: int, x0: int, ch: int, cw: int) -> float:
    y1, x1 = y0 + ch, x0 + cw
    return float(integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0])


def select_crop_window(
    hw: tuple[int, int],
    crop_size: int,
    mask: np.ndarray | None = None,
    gt: np.ndarray | None = None,
    ref: np.ndarray | None = None,
    min_mask_frac: float = 0.90,
    target_gt_frac: float = 0.35,
) -> tuple[int, int, int, int, dict[str, Any]]:
    """Select an informative crop_size x crop_size window (y0, y1, x0, x1, meta)."""
    h, w = hw
    ch = min(max(1, crop_size), h)
    cw = min(max(1, crop_size), w)
    area = float(ch * cw)

    if mask is None and gt is None and ref is None:
        y0 = max(0, (h - ch) // 2)
        x0 = max(0, (w - cw) // 2)
        return y0, y0 + ch, x0, x0 + cw, {
            "strategy": "center_fallback",
            "mask_frac": None,
            "gt_frac": None,
        }

    step = max(16, min(ch, cw) // 8)
    ys = list(range(0, max(1, h - ch + 1), step))
    xs = list(range(0, max(1, w - cw + 1), step))
    if ys[-1] != h - ch:
        ys.append(h - ch)
    if xs[-1] != w - cw:
        xs.append(w - cw)

    mask_f = mask.astype(np.float64) if mask is not None else None
    gt_bin = (gt > 0.5).astype(np.float64) if gt is not None else None
    if gt_bin is not None and mask_f is not None:
        gt_masked = gt_bin * mask_f
    else:
        gt_masked = gt_bin

    mask_int = _integral(mask_f) if mask_f is not None else None
    gt_int = _integral(gt_masked) if gt_masked is not None else None
    ref_int = _integral(ref) if ref is not None else None
    ref_sq_int = _integral(ref.astype(np.float64) ** 2) if ref is not None else None

    candidates: list[dict[str, float | int]] = []
    for y0 in ys:
        for x0 in xs:
            m_sum = _window_sum(mask_int, y0, x0, ch, cw) if mask_int is not None else area
            m_frac = m_sum / area
            if gt_int is not None:
                g_sum = _window_sum(gt_int, y0, x0, ch, cw)
                g_frac = (g_sum / m_sum) if m_sum > 0 else 0.0
            else:
                g_frac = -1.0
            if ref_int is not None and ref_sq_int is not None:
                r_mean = _window_sum(ref_int, y0, x0, ch, cw) / area
                r_sq_mean = _window_sum(ref_sq_int, y0, x0, ch, cw) / area
                r_var = max(0.0, r_sq_mean - r_mean * r_mean)
            else:
                r_var = 0.0
            candidates.append(
                {
                    "y0": y0,
                    "x0": x0,
                    "mask_frac": m_frac,
                    "gt_frac": g_frac,
                    "ref_var": r_var,
                }
            )

    strategy = "auto"
    pool = candidates
    if mask_int is not None:
        dense = [c for c in candidates if float(c["mask_frac"]) >= min_mask_frac]
        if dense:
            pool = dense
            strategy = f"dense_mask>={min_mask_frac:.2f}"
        else:
            best_m = max(float(c["mask_frac"]) for c in candidates)
            floor_m = max(0.0, best_m - 0.05)
            pool = [c for c in candidates if float(c["mask_frac"]) >= floor_m]
            strategy = f"max_mask_fallback({best_m:.3f})"

    if gt_int is not None:
        mixed = [c for c in pool if 0.02 <= float(c["gt_frac"]) <= 0.98]
        if mixed:
            pool = mixed
            strategy += f"+mixed_gt~{target_gt_frac:.2f}"
        else:
            strategy += "+gt_fallback"
        best = min(
            pool,
            key=lambda c: (
                abs(float(c["gt_frac"]) - target_gt_frac),
                -float(c["mask_frac"]),
                -float(c["ref_var"]),
            ),
        )
    elif ref_int is not None:
        strategy += "+max_ref_var"
        best = max(pool, key=lambda c: (float(c["ref_var"]), float(c["mask_frac"])))
    else:
        strategy += "+max_mask"
        best = max(pool, key=lambda c: float(c["mask_frac"]))

    y0 = int(best["y0"])
    x0 = int(best["x0"])
    meta = {
        "strategy": strategy,
        "mask_frac": round(float(best["mask_frac"]), 4) if mask_int is not None else None,
        "gt_frac": round(float(best["gt_frac"]), 4) if gt_int is not None else None,
        "ref_var": round(float(best["ref_var"]), 6) if ref_int is not None else None,
    }
    return y0, y0 + ch, x0, x0 + cw, meta


def safe_pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a_f = np.asarray(a, dtype=np.float64).ravel()
    b_f = np.asarray(b, dtype=np.float64).ravel()
    finite = np.isfinite(a_f) & np.isfinite(b_f)
    a_f = a_f[finite]
    b_f = b_f[finite]
    if a_f.size < 2:
        return float("nan")
    a_c = a_f - a_f.mean()
    b_c = b_f - b_f.mean()
    denom = float(np.sqrt(np.dot(a_c, a_c) * np.dot(b_c, b_c)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(a_c, b_c) / denom)


def safe_mae(a: np.ndarray, b: np.ndarray) -> float:
    a_f = np.asarray(a, dtype=np.float64).ravel()
    b_f = np.asarray(b, dtype=np.float64).ravel()
    finite = np.isfinite(a_f) & np.isfinite(b_f)
    if not np.any(finite):
        return float("nan")
    return float(np.abs(a_f[finite] - b_f[finite]).mean())


def fmt_metric(val: float | None, signed: bool = False) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{val:+.5f}" if signed else f"{val:.5f}"


def recommend_orientation(results: dict[bool, dict[str, float | None]]) -> tuple[str, str]:
    f_res = results[False]
    t_res = results[True]

    # 1. Primary criterion: correlation & MAE against reference prediction (--ref)
    rf_f, rf_t = f_res["r_ref"], t_res["r_ref"]
    mae_f, mae_t = f_res["mae_ref"], t_res["mae_ref"]
    if rf_f is not None and rf_t is not None and np.isfinite(rf_f) and np.isfinite(rf_t):
        winner = "--reverse (reverse=True)" if rf_t > rf_f else "default (reverse=False)"
        detail = (
            f"r_ref {rf_t:+.5f} vs {rf_f:+.5f} (delta={rf_t - rf_f:+.5f}), "
            f"MAE_ref {fmt_metric(mae_t)} vs {fmt_metric(mae_f)}"
        )
        if mae_f is not None and mae_t is not None and np.isfinite(mae_f) and np.isfinite(mae_t):
            mae_prefers_rev = mae_t < mae_f
            if (rf_t > rf_f) != mae_prefers_rev:
                detail += " [NOTE: r_ref and MAE_ref disagree; inspect crop visually]"
        return winner, detail

    # 2. Secondary criterion: correlation against ground truth (--gt)
    gt_f, gt_t = f_res["r_gt"], t_res["r_gt"]
    if gt_f is not None and gt_t is not None and np.isfinite(gt_f) and np.isfinite(gt_t):
        winner = "--reverse (reverse=True)" if gt_t > gt_f else "default (reverse=False)"
        detail = f"r_gt {gt_t:+.5f} vs {gt_f:+.5f} (delta={gt_t - gt_f:+.5f})"
        return winner, detail

    # 3. Tertiary criterion: MAE against reference if r_ref was constant/NaN
    if mae_f is not None and mae_t is not None and np.isfinite(mae_f) and np.isfinite(mae_t):
        winner = "--reverse (reverse=True)" if mae_t < mae_f else "default (reverse=False)"
        detail = f"MAE_ref {mae_t:.5f} vs {mae_f:.5f} (r_ref unavailable/constant)"
        return winner, detail

    return (
        "inconclusive (no --ref or --gt with variance)",
        "Supply --ref or --gt (or inspect saved crop predictions visually) to confirm layer order.",
    )


def main() -> int:
    args = parse_args()
    model_dir = Path(args.model_dir).expanduser().resolve()
    layers_dir = Path(args.layers).expanduser().resolve()
    if not model_dir.is_dir():
        print(f"ERROR: --model-dir not found: {model_dir}", file=sys.stderr)
        return 2
    if not layers_dir.is_dir():
        print(f"ERROR: --layers directory not found: {layers_dir}", file=sys.stderr)
        return 2

    ref = load_gray_unit(args.ref) if args.ref else None
    gt = load_gray_unit(args.gt) if args.gt else None
    mask = load_mask_bool(args.mask) if args.mask else None

    hw = infer_canvas_hw(layers_dir, mask, gt, ref)
    y0, y1, x0, x1, crop_meta = select_crop_window(
        hw=hw,
        crop_size=args.crop_size,
        mask=mask,
        gt=gt,
        ref=ref,
        min_mask_frac=args.min_mask_frac,
        target_gt_frac=args.target_gt_frac,
    )

    print(
        f"Selected crop y={y0}:{y1}, x={x0}:{x1} (canvas={hw[0]}x{hw[1]}, "
        f"strategy={crop_meta['strategy']}, mask_frac={crop_meta['mask_frac']}, "
        f"gt_frac={crop_meta['gt_frac']})"
    )

    model_dir_str = str(model_dir)
    if model_dir_str not in sys.path:
        sys.path.insert(0, model_dir_str)
    from ink8um import InkDetector, predict_stack, read_stack  # type: ignore

    stack = read_stack(str(layers_dir), depth=args.depth, clip_max=args.clip_max)[y0:y1, x0:x1]
    ref_c = ref[y0:y1, x0:x1] if ref is not None else None
    gt_c = gt[y0:y1, x0:x1] if gt is not None else None
    mask_c = mask[y0:y1, x0:x1] if mask is not None else np.ones(stack.shape[:2], dtype=bool)

    model = InkDetector.from_pretrained(model_dir_str)

    results: dict[bool, dict[str, float | None]] = {}
    for rev in (False, True):
        pred = np.asarray(
            predict_stack(
                model,
                stack,
                reverse=rev,
                stride=args.stride,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            ),
            dtype=np.float32,
        )
        pred = np.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
        eval_mask = mask_c & (pred > 0)
        if not np.any(eval_mask):
            eval_mask = mask_c

        mae_ref = safe_mae(pred[eval_mask], ref_c[eval_mask]) if ref_c is not None else None
        r_ref = safe_pearson_r(ref_c[eval_mask], pred[eval_mask]) if ref_c is not None else None
        r_gt = safe_pearson_r(gt_c[eval_mask], pred[eval_mask]) if gt_c is not None else None
        p_vals = pred[eval_mask]
        p50, p95, pmax = (
            (float(np.percentile(p_vals, 50)), float(np.percentile(p_vals, 95)), float(p_vals.max()))
            if p_vals.size > 0
            else (0.0, 0.0, 0.0)
        )

        results[rev] = {
            "mae_ref": mae_ref,
            "r_ref": r_ref,
            "r_gt": r_gt,
            "p50": p50,
            "p95": p95,
            "pmax": pmax,
            "n_eval": int(eval_mask.sum()),
        }
        print(
            f"reverse={str(rev):5s}  MAE_ref={fmt_metric(mae_ref)}  "
            f"r_ref={fmt_metric(r_ref, signed=True)}  r_gt={fmt_metric(r_gt, signed=True)}  "
            f"quantiles[p50/p95/max]=[{p50:.4f}/{p95:.4f}/{pmax:.4f}]  n={int(eval_mask.sum())}"
        )

    winner, detail = recommend_orientation(results)
    print(f"\nRECOMMENDATION: Use {winner} ({detail})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
