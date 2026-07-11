"""Compare true legacy, CV2 legacy-rowwise, and CV2 once-per-object weight maps.

Example:
    PYTHONPATH=python/zf_cht_cell_counter/src python \
        python/experiments/training/weight_map_backend_comp.py /path/to/patch_dir \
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
    compare_weight_map_backends,
    make_weight_map_by_backend,
    plot_weight_backend_comparison,
)
from zf_cht_cell_counter.utils.image_io import _load_seg_mask

BACKENDS = ["true_legacy", "cv2_legacy_rowwise", "cv2_once_per_object"]
PAIR_PREFIXES = [
    "true_legacy_vs_cv2_legacy_rowwise",
    "true_legacy_vs_cv2_once_per_object",
    "cv2_legacy_rowwise_vs_cv2_once_per_object",
]

def _as_float_scalar(value: Any) -> float:
    arr = np.asarray(value).squeeze()
    if arr.size != 1:
        raise ValueError(f"Expected scalar-like value, got shape {arr.shape}")
    return float(arr)


def parse_anchor(value: str) -> tuple[int, int]:
    parts = value.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Anchor must be formatted as x,y; e.g. -1,-1 or 10,10")
    return int(parts[0]), int(parts[1])

def save_backend_arrays(
    seg_path: Path,
    save_arrays_dir: Path,
    *,
    sigma: float,
    maximum: float,
    ring_size: int,
    dilation_anchor: tuple[int, int],
) -> None:
    save_arrays_dir.mkdir(parents=True, exist_ok=True)
    cell_seg = _load_seg_mask(seg_path)

    maps = {
        backend: make_weight_map_by_backend(
            cell_seg,
            sigma=sigma,
            maximum=maximum,
            backend=backend,
            ring_size=ring_size,
            dilation_anchor=dilation_anchor,
        ).astype(np.float32)
        for backend in BACKENDS
    }

    stem = seg_path.name.removesuffix(".npy")
    for backend, arr in maps.items():
        np.save(save_arrays_dir / f"{stem}_{backend}_weight.npy", arr, allow_pickle=False)

    for a, b in [
        ("true_legacy", "cv2_legacy_rowwise"),
        ("true_legacy", "cv2_once_per_object"),
        ("cv2_legacy_rowwise", "cv2_once_per_object"),
    ]:
        np.save(save_arrays_dir / f"{stem}_{a}_vs_{b}_abs_diff.npy", np.abs(maps[a] - maps[b]), allow_pickle=False)
        np.save(save_arrays_dir / f"{stem}_{b}_minus_{a}_signed_diff.npy", maps[b] - maps[a], allow_pickle=False)

def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"patches": 0}

    summary: dict[str, Any] = {"patches": len(rows)}
    for prefix in PAIR_PREFIXES:
        summary[f"{prefix}_array_equal_count"] = sum(1 for row in rows if row[f"{prefix}_array_equal"])
        summary[f"{prefix}_allclose_1e-5_count"] = sum(1 for row in rows if row[f"{prefix}_allclose_1e-5"])
        for suffix in ["mean_abs_diff", "p95_abs_diff", "max_abs_diff"]:
            key = f"{prefix}_{suffix}"
            vals = np.asarray([row[key] for row in rows], dtype=np.float64)
            summary[f"{key}_mean"] = float(np.nanmean(vals))
            summary[f"{key}_p95"] = float(np.nanpercentile(vals, 95))
            summary[f"{key}_max"] = float(np.nanmax(vals))

    for key in ["ring_diff_pixels", "ring_diff_fraction"]:
        vals = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(np.nanmean(vals))
        summary[f"{key}_p95"] = float(np.nanpercentile(vals, 95))
        summary[f"{key}_max"] = float(np.nanmax(vals))
    return summary

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare true legacy, CV2 legacy-rowwise, and CV2 once-per-object weight maps."
        )
    parser.add_argument("patch_dir", type=Path, help="Directory containing *_seg.npy masks.")
    parser.add_argument("--sigma", type=float, default=4.1, help="Gaussian sigma for all implementations.")
    parser.add_argument("--maximum", type=_as_float_scalar, default=7.0, help="Maximum cell weight for all implementations.")
    parser.add_argument("--cell-ext", default="_seg.npy", help="Segmentation mask suffix to compare.")
    parser.add_argument("--ring-size", type=int, default=20, help="Square dilation footprint/kernel size.")
    parser.add_argument("--dilation-anchor", type=parse_anchor, default=(-1, -1), help="OpenCV dilation anchor as x,y.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of patches to compare.")
    parser.add_argument("--save-csv", type=Path, default=None, help="Optional CSV path for per-patch metrics.")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional JSON path for summary and per-patch metrics.")
    parser.add_argument("--save-arrays-dir", type=Path, default=None, help="Optional directory for backend and diff arrays.")
    parser.add_argument("--save-figures-dir", type=Path, default=None, help="Optional directory for per-patch comparison PNGs.")
    args = parser.parse_args()

    patch_dir = Path(os.path.expanduser(str(args.patch_dir)))

    rows = compare_weight_map_backends(
        patch_dir,
        sigma=args.sigma,
        maximum=args.maximum,
        cell_ext=args.cell_ext,
        ring_size=args.ring_size,
        dilation_anchor=args.dilation_anchor,
        max_files=args.limit,
        out_csv=args.save_csv,
    )

    seg_paths = [Path(row["path"]) for row in rows]
    for seg_path in seg_paths:
        if args.save_arrays_dir is not None:
            save_backend_arrays(
                seg_path,
                args.save_arrays_dir,
                sigma=args.sigma,
                maximum=args.maximum,
                ring_size=args.ring_size,
                dilation_anchor=args.dilation_anchor,
            )
        if args.save_figures_dir is not None:
            args.save_figures_dir.mkdir(parents=True, exist_ok=True)
            stem = seg_path.name.removesuffix(".npy")
            plot_weight_backend_comparison(
                seg_path,
                sigma=args.sigma,
                maximum=args.maximum,
                ring_size=args.ring_size,
                dilation_anchor=args.dilation_anchor,
                out_path=args.save_figures_dir / f"{stem}_weight_backend_comparison.png",
            )

    summary = summarize(rows)
    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.save_csv is not None and not rows:
        args.save_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.save_csv.open("w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=[]).writeheader()
            
    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps({"summary": summary, "patches": rows}, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
