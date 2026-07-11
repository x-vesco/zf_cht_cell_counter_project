"""Validation entry point for legacy-like ROI-local CHT preprocessing.

This script intentionally lives outside the legacy ``cht_patching.py`` module.
It provides a lightweight synthetic validation suite for centroid cleanup and can
optionally run the ROI-local pipeline over a real dataset root to produce
``roi_meta.json``/benchmark metadata for A/B review.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from zf_cht_cell_counter.preproc import cht_roi_local as roi


def run_synthetic_validation() -> dict:
    img = np.zeros((80, 100), dtype=np.uint8)
    img[20:60, 30:70] = 200
    _, _, found, meta = roi._fish_centroid_cv2_legacy_like(img, downsample=0.5, return_metadata=True)

    mask = np.ones((30, 30), dtype=bool)
    mask[5:8, 5:8] = False
    mask[10:15, 10:15] = False
    filled = roi._fill_small_holes_cv2(mask, area_threshold=20)

    components = np.zeros((20, 20), dtype=bool)
    components[5:15, 3:8] = True
    components[5:15, 10:15] = True
    cleaned = roi._remove_small_objects_cv2(roi._fill_small_holes_cv2(components, 100), 1)
    num_labels, *_ = roi.cv2.connectedComponentsWithStats(cleaned.astype(np.uint8), connectivity=8)

    return {
        "synthetic_fish_found": bool(found),
        "fish_centroid_meta": meta,
        "small_hole_filled": bool(filled[6, 6]),
        "large_hole_retained": bool(not filled[12, 12]),
        "nearby_components_after_cleanup": int(num_labels - 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default=None, help="Optional image root for an ROI-local validation run.")
    parser.add_argument("--output-parent", type=Path, default=None, help="Output parent for optional real-data validation.")
    parser.add_argument("--fish-centroid-downsample", type=float, default=0.5)
    parser.add_argument("--roi-center-method", choices=["max_foreground_local", "extent_center"], default="max_foreground_local")
    args = parser.parse_args()

    result = {"synthetic": run_synthetic_validation()}
    if args.root_dir is not None:
        output_parent = args.output_parent or Path(tempfile.mkdtemp(prefix="cht_roi_local_validation_"))
        cht_dir = output_parent / "cht_train"
        patch_dir = output_parent / "patches"
        patch_height, cht_final_dim, meta = roi.dir_image_proc_cht_roi_local(
            root_dir=args.root_dir,
            cht_train_dir=cht_dir,
            patch_dir=patch_dir,
            fish_centroid_method="cv2_legacy_like",
            fish_centroid_downsample=args.fish_centroid_downsample,
            roi_center_method=args.roi_center_method,
            benchmark=True,
        )
        result["real_data"] = {
            "output_parent": str(output_parent),
            "patch_height": int(patch_height),
            "cht_final_dim": int(cht_final_dim),
            "image_count": len(meta.get("images", [])),
            "roi_meta_path": str(output_parent / "roi_meta.json"),
            "roi_benchmark_path": str(output_parent / "roi_benchmark.csv"),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
