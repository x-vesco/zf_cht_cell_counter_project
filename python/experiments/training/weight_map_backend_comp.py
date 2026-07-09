"""Compare legacy skimage/SciPy and new OpenCV additive weight maps.

Example:
    PYTHONPATH=python/zf_cht_cell_counter/src python \
        python/experiments/training/compare_weight_map_backends.py /path/to/patch_dir \
        --sigma 4.1 --maximum 7 --limit 20 --save-csv /tmp/weight_compare.csv \
        --save-figures-dir /tmp/weight_compare_figures
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_SRC = REPO_ROOT / "python" / "zf_cht_cell_counter" / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

import numpy as np

from zf_cht_cell_counter.training.weight_adj_area import (
    dilate_rect_cv2,
    legacy_ring_mask_skimage_scipy,
    make_weight_map_additive_cv2_fullpatch,
    make_weight_map_legacy_skimage_scipy,
)
from zf_cht_cell_counter.utils.image_io import _load_seg_mask


def _as_float_scalar(value: Any) -> float:
    arr = np.asarray(value).squeeze()
    if arr.size != 1:
        raise ValueError(f"Expected scalar-like value, got shape {arr.shape}")
    return float(arr)


def cv2_ring_mask(cell_seg: np.ndarray, ring_size: int = 20, dilation_anchor=(-1, -1)) -> np.ndarray:
    hspcs_binary = (cell_seg > 0).astype(np.uint8)
    hspcs_surround = dilate_rect_cv2(hspcs_binary, size=ring_size, anchor=dilation_anchor)
    return ((hspcs_surround > 0) & (hspcs_binary == 0)).astype(np.uint8)



def save_weight_map_comparison_figure(
    fig_path: Path,
    old_weight: np.ndarray,
    new_weight: np.ndarray,
    *,
    title: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    signed_diff = new_weight.astype(np.float32) - old_weight.astype(np.float32)
    heat_min = float(np.nanmin([np.nanmin(old_weight), np.nanmin(new_weight)]))
    heat_max = float(np.nanmax([np.nanmax(old_weight), np.nanmax(new_weight)]))
    diff_abs_max = float(np.nanmax(np.abs(signed_diff)))

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

    old_im = axes[0].imshow(old_weight, cmap="plasma", vmin=heat_min, vmax=heat_max)
    axes[0].set_title("Legacy weight")
    axes[0].axis("off")
    fig.colorbar(old_im, ax=axes[0], fraction=0.046, pad=0.04)

    new_im = axes[1].imshow(new_weight, cmap="plasma", vmin=heat_min, vmax=heat_max)
    axes[1].set_title("CV2 weight")
    axes[1].axis("off")
    fig.colorbar(new_im, ax=axes[1], fraction=0.046, pad=0.04)

    if diff_abs_max > 0 and np.isfinite(diff_abs_max):
        diff_im = axes[2].imshow(signed_diff, cmap="bwr", vmin=-diff_abs_max, vmax=diff_abs_max)
    else:
        diff_im = axes[2].imshow(signed_diff, cmap="bwr", vmin=-1.0, vmax=1.0)
    axes[2].set_title("CV2 - legacy diff\nred=CV2 higher, blue=CV2 lower")
    axes[2].axis("off")
    fig.colorbar(diff_im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(title)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

def compare_one_patch(
    seg_path: Path,
    *,
    sigma: float,
    maximum: float,
    ring_size: int,
    dilation_anchor: tuple[int, int],
    save_arrays_dir: Path | None = None,
    save_figures_dir: Path | None = None,
) -> dict[str, Any]:
    cell_seg = _load_seg_mask(seg_path)
    cell_seg = np.asarray(cell_seg).squeeze()

    old_weight = make_weight_map_legacy_skimage_scipy(
        cell_seg,
        sigma=sigma,
        maximum=maximum,
        ring_size=ring_size,
    )
    new_weight = make_weight_map_additive_cv2_fullpatch(
        cell_seg,
        sigma=sigma,
        maximum=maximum,
        ring_size=ring_size,
        dilation_anchor=dilation_anchor,
    )

    signed_diff = new_weight.astype(np.float32) - old_weight.astype(np.float32)
    diff = np.abs(signed_diff)
    old_ring = legacy_ring_mask_skimage_scipy(cell_seg, ring_size=ring_size)
    new_ring = cv2_ring_mask(cell_seg, ring_size=ring_size, dilation_anchor=dilation_anchor)

    if save_arrays_dir is not None:
        save_arrays_dir.mkdir(parents=True, exist_ok=True)
        stem = seg_path.name.removesuffix(".npy")
        np.save(save_arrays_dir / f"{stem}_legacy_weight.npy", old_weight.astype(np.float32), allow_pickle=False)
        np.save(save_arrays_dir / f"{stem}_cv2_weight.npy", new_weight.astype(np.float32), allow_pickle=False)
        np.save(save_arrays_dir / f"{stem}_abs_diff.npy", diff.astype(np.float32), allow_pickle=False)
        np.save(save_arrays_dir / f"{stem}_signed_diff.npy", signed_diff.astype(np.float32), allow_pickle=False)

    if save_figures_dir is not None:
        stem = seg_path.name.removesuffix(".npy")
        save_weight_map_comparison_figure(
            save_figures_dir / f"{stem}_weight_comparison.png",
            old_weight,
            new_weight,
            title=seg_path.name,
        )

    return {
        "path": str(seg_path),
        "shape": list(cell_seg.shape),
        "labels": int(np.unique(cell_seg[cell_seg > 0]).size),
        "array_equal": bool(np.array_equal(old_weight, new_weight)),
        "allclose_1e-5": bool(np.allclose(old_weight, new_weight, atol=1e-5, rtol=0, equal_nan=True)),
        "mean_abs_diff": float(np.nanmean(diff)),
        "p95_abs_diff": float(np.nanpercentile(diff, 95)),
        "max_abs_diff": float(np.nanmax(diff)),
        "ring_diff_pixels": int(np.count_nonzero(old_ring != new_ring)),
        "ring_diff_fraction": float(np.count_nonzero(old_ring != new_ring) / old_ring.size),
        "legacy_min": float(np.nanmin(old_weight)),
        "legacy_max": float(np.nanmax(old_weight)),
        "cv2_min": float(np.nanmin(new_weight)),
        "cv2_max": float(np.nanmax(new_weight)),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"patches": 0}

    numeric_keys = [
        "mean_abs_diff",
        "p95_abs_diff",
        "max_abs_diff",
        "ring_diff_pixels",
        "ring_diff_fraction",
    ]
    summary: dict[str, Any] = {
        "patches": len(rows),
        "array_equal_count": sum(1 for row in rows if row["array_equal"]),
        "allclose_1e-5_count": sum(1 for row in rows if row["allclose_1e-5"]),
    }
    for key in numeric_keys:
        vals = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(np.nanmean(vals))
        summary[f"{key}_p95"] = float(np.nanpercentile(vals, 95))
        summary[f"{key}_max"] = float(np.nanmax(vals))
    return summary


def parse_anchor(value: str) -> tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Anchor must be formatted as x,y; e.g. -1,-1 or 10,10")
    return int(parts[0]), int(parts[1])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare legacy skimage/SciPy and new OpenCV additive weight maps on a patch directory."
    )
    parser.add_argument("patch_dir", type=Path, help="Directory containing *_seg.npy masks.")
    parser.add_argument("--sigma", type=float, default=4.1, help="Gaussian sigma for both implementations.")
    parser.add_argument("--maximum", type=_as_float_scalar, default=7.0, help="Maximum cell weight for both implementations.")
    parser.add_argument("--cell-ext", default="_seg.npy", help="Segmentation mask suffix to compare.")
    parser.add_argument("--ring-size", type=int, default=20, help="Square dilation footprint/kernel size.")
    parser.add_argument("--dilation-anchor", type=parse_anchor, default=(-1, -1), help="OpenCV dilation anchor as x,y.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of patches to compare.")
    parser.add_argument("--save-csv", type=Path, default=None, help="Optional CSV path for per-patch metrics.")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional JSON path for summary and per-patch metrics.")
    parser.add_argument("--save-arrays-dir", type=Path, default=None, help="Optional directory for legacy/CV2/diff arrays.")
    parser.add_argument("--save-figures-dir", type=Path, default=None, help="Optional directory for per-patch comparison PNGs.")
    args = parser.parse_args()

    patch_dir = Path(os.path.expanduser(str(args.patch_dir)))
    seg_paths = sorted(p for p in patch_dir.iterdir() if p.name.endswith(args.cell_ext))
    if args.limit is not None:
        seg_paths = seg_paths[: args.limit]

    rows = [
        compare_one_patch(
            p,
            sigma=args.sigma,
            maximum=args.maximum,
            ring_size=args.ring_size,
            dilation_anchor=args.dilation_anchor,
            save_arrays_dir=args.save_arrays_dir,
            save_figures_dir=args.save_figures_dir,
        )
        for p in seg_paths
    ]
    summary = summarize(rows)

    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.save_csv is not None and rows:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.save_csv.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps({"summary": summary, "patches": rows}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
