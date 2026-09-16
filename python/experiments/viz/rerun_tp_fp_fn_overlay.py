#!/usr/bin/env python3
"""Regenerate TP/FP/FN overlays for every matching mask pair in a directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from zf_cht_cell_counter.utils.viz import map_tp_fp_fn


def load_mask(path: Path) -> np.ndarray:
    """Load a 2-D instance-label mask from NPY or an image file."""
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        array = np.asarray(Image.open(path))

    if array.ndim != 2:
        raise ValueError(
            f"Expected a 2-D mask at {path}, got shape {array.shape}"
        )

    return array


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--directory",
        type=Path,
        help="Directory containing masks and background images",
    )
    parser.add_argument(
        "--gt-suffix",
        default="_seg.npy",
        help="Suffix identifying ground-truth masks",
    )
    parser.add_argument(
        "--pred-suffix",
        default="_inst.npy",
        help="Prediction-mask suffix appended to each root",
    )
    parser.add_argument(
        "--background-suffix",
        default=".png",
        help="Background-image suffix appended to each root",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "~/network/X/Labs/Blaser/staff/xavier/manuscripts/"
            "zf_im/figs/py_imgs/uw_images"
        ).expanduser(),
        help="Output directory; defaults to the zf_im manuscript py_imgs directory",
    )
    parser.add_argument(
        "--output-suffix",
        default="_overlap_outline.png",
    )
    parser.add_argument(
        "--outline-width",
        type=int,
        default=3,
        help="Stroke width in pixels (default: 3)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--roi-style",
        choices=("outline", "bbox"),
        default="outline",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    directory = args.directory.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not directory.is_dir():
        raise SystemExit(f"Directory does not exist: {directory}")

    output_dir.mkdir(parents=True, exist_ok=True)

    gt_paths = sorted(directory.glob(f"*{args.gt_suffix}"))

    if not gt_paths:
        raise SystemExit(
            f"No files matching *{args.gt_suffix} in {directory}"
        )

    completed = 0

    for gt_path in gt_paths:
        root = gt_path.name[: -len(args.gt_suffix)]

        pred_path = directory / f"{root}{args.pred_suffix}"
        background_path = directory / f"{root}{args.background_suffix}"

        if not pred_path.is_file():
            print(f"SKIP {root}: missing {pred_path.name}")
            continue

        save_path = output_dir / f"{root}{args.output_suffix}"

        _, summary = map_tp_fp_fn(
            gt_masks=load_mask(gt_path),
            pred_masks=load_mask(pred_path),
            iou_threshold=args.iou_threshold,
            alpha=args.alpha,
            roi_style=args.roi_style,
            outline_width=args.outline_width,
            background=(
                background_path if background_path.is_file() else None
            ),
            save_path=save_path,
        )

        completed += 1

        print(
            f"WROTE {save_path} "
            f"(TP={summary['tp']}, "
            f"FP={summary['fp']}, "
            f"FN={summary['fn']})"
        )

    print(f"Completed {completed} overlay(s).")


if __name__ == "__main__":
    main()
