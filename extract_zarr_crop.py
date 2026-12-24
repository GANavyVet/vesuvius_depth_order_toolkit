#!/usr/bin/env python3
"""Extract a 24-layer 2D PNG crop stack from an OME-Zarr volume.

Writes numbered 8-bit PNG slices (`00.png`, `01.png`, ...) into `--out-dir` so
2D surface-stack tools such as `check_depth_order.py` can consume them directly.
Uses bounded chunk-probing so large OME-Zarr volumes never load fully into RAM.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import zarr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract a (depth, crop_size, crop_size) window from an .ome.zarr "
            "volume and save 2D PNG slices (00.png .. NN.png) for check_depth_order.py."
        )
    )
    parser.add_argument(
        "--zarr",
        required=True,
        help="Path to input .ome.zarr group or array.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory where 00.png .. NN.png will be written.",
    )
    parser.add_argument(
        "--level",
        default="0",
        help="Pyramid resolution level inside the .ome.zarr group (default: 0).",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=24,
        help="Number of consecutive Z layers to extract (default: 24).",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=256,
        help="Spatial YxX crop size in pixels (default: 256).",
    )
    parser.add_argument(
        "--z0",
        type=int,
        default=None,
        help="Optional Z center coordinate (defaults to auto high-variance selection).",
    )
    parser.add_argument(
        "--y0",
        type=int,
        default=None,
        help="Optional Y center coordinate (defaults to auto high-variance selection).",
    )
    parser.add_argument(
        "--x0",
        type=int,
        default=None,
        help="Optional X center coordinate (defaults to auto high-variance selection).",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=0,
        help="Channel index if input array is 4D (C, Z, Y, X) (default: 0).",
    )
    return parser.parse_args()


def _available_group_levels(grp: Any) -> list[str]:
    levels: list[str] = []
    # Prefer multiscale order from .zattrs when present
    try:
        ms = grp.attrs.get("multiscales")
        if isinstance(ms, list) and ms:
            for ds in ms[0].get("datasets", []):
                path = ds.get("path")
                if isinstance(path, str) and path in grp:
                    levels.append(path)
    except Exception:
        pass
    # Include any remaining array keys (zarr v2 & v3 safe via grp.keys())
    try:
        for k in grp.keys():
            if k not in levels:
                levels.append(str(k))
    except Exception:
        pass
    return levels


def _extract_axes_and_scale(grp: Any, level_key: str) -> tuple[list[str] | None, list[float] | None]:
    try:
        ms = grp.attrs.get("multiscales")
        if not (isinstance(ms, list) and ms):
            return None, None
        m0 = ms[0]
        axes = [str(a.get("name", "?")) for a in m0.get("axes", []) if isinstance(a, dict)] or None
        scale = None
        for ds in m0.get("datasets", []):
            if str(ds.get("path")) == str(level_key):
                for ct in ds.get("coordinateTransformations", []):
                    if ct.get("type") == "scale" and isinstance(ct.get("scale"), list):
                        scale = [float(v) for v in ct["scale"]]
                        break
        return axes, scale
    except Exception:
        return None, None


def open_ome_zarr_array(zarr_path: Path, requested_level: str) -> tuple[Any, str, list[str] | None, list[float] | None]:
    obj = zarr.open(str(zarr_path), mode="r")
    if isinstance(obj, zarr.Array):
        return obj, "(root array)", None, None

    avail = _available_group_levels(obj)
    if not avail:
        raise ValueError(f"No array datasets found inside Zarr group: {zarr_path}")

    level_key = str(requested_level)
    if level_key not in obj:
        if level_key == "0":
            fallback = avail[0]
            print(
                f"[WARN] Requested default level '{level_key}' not found in {zarr_path.name} "
                f"(available: {avail}); falling back to highest-resolution level '{fallback}'."
            )
            level_key = fallback
        else:
            raise KeyError(
                f"Requested level '{level_key}' not found in {zarr_path} (available: {avail})"
            )

    arr = obj[level_key]
    if not isinstance(arr, zarr.Array):
        raise TypeError(f"Selected level '{level_key}' in {zarr_path} is not a Zarr array")
    axes, scale = _extract_axes_and_scale(obj, level_key)
    return arr, level_key, axes, scale


def _clamp_window(center: int, win: int, limit: int) -> tuple[int, int]:
    win = min(max(1, win), limit)
    start = max(0, min(center - win // 2, limit - win))
    return start, start + win


def _read_subvolume(arr: Any, channel: int, zs: slice, ys: slice, xs: slice) -> np.ndarray:
    if arr.ndim == 3:
        return np.asarray(arr[zs, ys, xs])
    if arr.ndim == 4:
        return np.asarray(arr[channel, zs, ys, xs])
    raise ValueError(f"Unsupported Zarr array ndim={arr.ndim} (expected 3D ZYX or 4D CZYX)")


def auto_select_high_variance_center(
    arr: Any,
    channel: int,
    z_dim: int,
    y_dim: int,
    x_dim: int,
    depth: int,
    crop_size: int,
    z0_fixed: int | None,
    y0_fixed: int | None,
    x0_fixed: int | None,
) -> tuple[int, int, int, dict[str, float]]:
    """Bounded-RAM 3D probe grid to locate a non-empty, high-variance window."""
    def axis_grid(dim: int, win: int, fixed: int | None, n_pts: int) -> list[int]:
        if fixed is not None:
            return [max(0, min(int(fixed), dim - 1))]
        lo = min(dim - 1, max(win // 2, int(dim * 0.12)))
        hi = max(lo, min(dim - 1 - win // 2, int(dim * 0.88)))
        if hi <= lo:
            return [dim // 2]
        return sorted({int(round(v)) for v in np.linspace(lo, hi, n_pts)})

    z_pts = axis_grid(z_dim, depth, z0_fixed, 7)
    y_pts = axis_grid(y_dim, crop_size, y0_fixed, 7)
    x_pts = axis_grid(x_dim, crop_size, x0_fixed, 7)

    pz = min(4, depth, z_dim)
    py = min(32, crop_size, y_dim)
    px = min(32, crop_size, x_dim)

    candidates: list[tuple[float, float, int, int, int]] = []
    for cz in z_pts:
        zs0, zs1 = _clamp_window(cz, pz, z_dim)
        for cy in y_pts:
            ys0, ys1 = _clamp_window(cy, py, y_dim)
            for cx in x_pts:
                xs0, xs1 = _clamp_window(cx, px, x_dim)
                blk = _read_subvolume(arr, channel, slice(zs0, zs1), slice(ys0, ys1), slice(xs0, xs1))
                blk_f = np.nan_to_num(blk.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                nz = float((blk_f > 0).mean())
                std = float(blk_f.std())
                score = std * (0.25 + 0.75 * nz) if nz > 0.05 else 0.0
                candidates.append((score, std, cz, cy, cx))

    candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
    top_k = candidates[:5]

    best_meta = {"probe_std": 0.0, "crop_std": 0.0, "nonzero_frac": 0.0}
    best_center = (z_dim // 2, y_dim // 2, x_dim // 2)
    best_score = -1.0

    # Refine top 5 candidates using full spatial window across 4 Z slices
    for _, p_std, cz, cy, cx in top_k:
        zs0, zs1 = _clamp_window(cz, min(4, depth), z_dim)
        ys0, ys1 = _clamp_window(cy, crop_size, y_dim)
        xs0, xs1 = _clamp_window(cx, crop_size, x_dim)
        blk = _read_subvolume(arr, channel, slice(zs0, zs1), slice(ys0, ys1), slice(xs0, xs1))
        blk_f = np.nan_to_num(blk.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        nz = float((blk_f > 0).mean())
        c_std = float(blk_f.std())
        score = c_std * nz
        if score > best_score:
            best_score = score
            best_center = (cz, cy, cx)
            best_meta = {
                "probe_std": round(p_std, 4),
                "crop_std": round(c_std, 4),
                "nonzero_frac": round(nz, 4),
            }

    return best_center[0], best_center[1], best_center[2], best_meta


def to_uint8_volume(vol: np.ndarray) -> tuple[np.ndarray, str]:
    if vol.dtype == np.uint8:
        return vol, "uint8 (native)"
    if vol.dtype == np.uint16:
        return (vol >> 8).astype(np.uint8), "uint16 >> 8 -> uint8"
    vf = np.nan_to_num(vol.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(vf, 0.5))
    hi = float(np.percentile(vf, 99.5))
    if hi <= lo:
        return np.zeros(vf.shape, dtype=np.uint8), f"{vol.dtype} constant -> zeros uint8"
    scaled = np.clip((vf - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    return scaled, f"{vol.dtype} p0.5..p99.5 [{lo:.4g}, {hi:.4g}] -> uint8"


def main() -> int:
    args = parse_args()
    zarr_path = Path(args.zarr).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    if not zarr_path.exists():
        print(f"ERROR: --zarr path not found: {zarr_path}", file=sys.stderr)
        return 2

    arr, level_key, axes, scale = open_ome_zarr_array(zarr_path, args.level)
    print(
        f"Opened Zarr array: level={level_key}  shape={arr.shape}  chunks={arr.chunks}  "
        f"dtype={arr.dtype}  axes={axes}  scale={scale}"
    )

    if arr.ndim == 3:
        z_dim, y_dim, x_dim = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    elif arr.ndim == 4:
        c_dim, z_dim, y_dim, x_dim = (int(s) for s in arr.shape)
        if not (0 <= args.channel < c_dim):
            print(f"ERROR: --channel {args.channel} out of range for C={c_dim}", file=sys.stderr)
            return 2
        print(f"Using 4D channel={args.channel} of C={c_dim} -> spatial (Z,Y,X)=({z_dim}, {y_dim}, {x_dim})")
    else:
        print(f"ERROR: unsupported array ndim={arr.ndim} (expected 3D or 4D)", file=sys.stderr)
        return 2

    if args.z0 is not None and args.y0 is not None and args.x0 is not None:
        cz, cy, cx = args.z0, args.y0, args.x0
        sel_mode = "user_coords"
        sel_meta: dict[str, float] = {}
    else:
        cz, cy, cx, sel_meta = auto_select_high_variance_center(
            arr=arr,
            channel=args.channel,
            z_dim=z_dim,
            y_dim=y_dim,
            x_dim=x_dim,
            depth=args.depth,
            crop_size=args.crop_size,
            z0_fixed=args.z0,
            y0_fixed=args.y0,
            x0_fixed=args.x0,
        )
        sel_mode = "auto_high_variance"

    z_start, z_end = _clamp_window(cz, args.depth, z_dim)
    y_start, y_end = _clamp_window(cy, args.crop_size, y_dim)
    x_start, x_end = _clamp_window(cx, args.crop_size, x_dim)

    raw_crop = _read_subvolume(
        arr, args.channel, slice(z_start, z_end), slice(y_start, y_end), slice(x_start, x_end)
    )
    u8_crop, conv_note = to_uint8_volume(raw_crop)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale numbered PNGs in out_dir beyond the newly written count
    for old_png in out_dir.glob("*.png"):
        if old_png.stem.isdigit():
            old_png.unlink()

    n_slices = int(u8_crop.shape[0])
    pad = max(2, len(str(n_slices - 1)))
    for idx in range(n_slices):
        slice_path = out_dir / f"{idx:0{pad}d}.png"
        Image.fromarray(u8_crop[idx]).save(slice_path)

    print(
        f"Extracted crop ({sel_mode}): center=({cz}, {cy}, {cx})  "
        f"slice=[z={z_start}:{z_end}, y={y_start}:{y_end}, x={x_start}:{x_end}]  "
        f"crop_shape={u8_crop.shape}  conversion='{conv_note}'"
    )
    print(
        f"Crop uint8 stats: min={int(u8_crop.min())}  p50={float(np.percentile(u8_crop, 50)):.1f}  "
        f"p95={float(np.percentile(u8_crop, 95)):.1f}  max={int(u8_crop.max())}  "
        f"std={float(u8_crop.std()):.2f}  nonzero_frac={float((u8_crop > 0).mean()):.4f}"
        + (f"  auto_meta={sel_meta}" if sel_meta else "")
    )
    print(f"Wrote {n_slices} PNG slices (00.png .. {n_slices - 1:0{pad}d}.png) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
