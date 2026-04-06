"""Minimal loader-debug script for micro-sam training data.

Example:
  python debug_print_loaders.py --img_dir /path/to/dataset --goal_diameter 15
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from torch_em.data import MinInstanceSampler
import micro_sam.training as sam_training

current_dir = os.path.dirname(__file__)
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)

from benchmark_comp.benchmark_utils import (
    RawResizeTransform,
    LabelResizeTransform,
    save_tensor_lists,
    find_diameter_aware_scale_factor,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Print micro-sam loader diagnostics.")
    parser.add_argument("--img_dir", type=str, required=True, help="Dataset root with train/test/validation.")
    parser.add_argument("--rgb_to_grey", type=str, default="pick_red")
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--final_hw", type=int, default=None)
    parser.add_argument("--scale_factor", type=float, default=None)
    parser.add_argument("--goal_diameter", type=float, default=None)
    return parser


def describe_batch(name: str, loader) -> None:
    raw, label = next(iter(loader))
    print(
        f"[{name}] batch raw shape={tuple(raw.shape)} dtype={raw.dtype}; "
        f"label shape={tuple(label.shape)} dtype={label.dtype}"
    )
    print(f"[{name}] label unique sample count={int(label[0].unique().numel())}")


def main() -> int:
    args = build_parser().parse_args()
    img_dir = Path(args.img_dir).expanduser().resolve()
    assert img_dir.exists(), f"{img_dir} does not exist"

    if args.final_hw is None and args.scale_factor is None and isinstance(args.goal_diameter, float):
        scale_factor, med_d, _ = find_diameter_aware_scale_factor(
            input_dir=img_dir / "train",
            goal_diameter=args.goal_diameter,
        )
        print(f"[diameter] estimated_median={med_d:.4f} target={args.goal_diameter:.4f} scale_factor={scale_factor:.4f}")
    else:
        scale_factor = args.scale_factor
        print(f"[diameter] using provided transforms final_hw={args.final_hw} scale_factor={scale_factor}")

    raw_transform = RawResizeTransform(
        rgb_to_grey=args.rgb_to_grey,
        final_hw=args.final_hw,
        scale_factor=scale_factor,
    )
    label_transform = LabelResizeTransform(
        final_hw=args.final_hw,
        scale_factor=scale_factor,
    )

    _, _, train_img_paths, train_label_paths = save_tensor_lists(
        search_dir=img_dir / "train",
        normalize01=False,
        remove_empty=True,
        return_img_paths=True,
        return_cached_label_paths=True,
        return_og_hw=False,
    )
    _, _, test_img_paths, test_label_paths = save_tensor_lists(
        search_dir=img_dir / "test",
        normalize01=False,
        remove_empty=True,
        return_img_paths=True,
        return_cached_label_paths=True,
        return_og_hw=False,
    )

    print(f"[train] pairs={len(train_img_paths)}")
    print(f"[test ] pairs={len(test_img_paths)}")
    if train_img_paths:
        print(f"[train] first raw={train_img_paths[0]}")
        print(f"[train] first lbl={train_label_paths[0]}")
    if test_img_paths:
        print(f"[test ] first raw={test_img_paths[0]}")
        print(f"[test ] first lbl={test_label_paths[0]}")

    c = 3 if args.rgb_to_grey in ("rgb", "none", "rep_red", "rep_blue", "rep_green") else 1
    patch_shape = (c, args.patch_size, args.patch_size)
    print(f"[config] patch_shape={patch_shape} batch_size={args.batch_size}")

    train_loader = sam_training.default_sam_loader(
        raw_paths=train_img_paths,
        raw_key=None,
        label_paths=train_label_paths,
        label_key=None,
        with_segmentation_decoder=True,
        patch_shape=patch_shape,
        batch_size=args.batch_size,
        is_seg_dataset=True,
        shuffle=True,
        raw_transform=raw_transform,
        label_transform=label_transform,
        sampler=MinInstanceSampler(min_num_instances=2),
        max_sampling_attempts=1000,
        min_size=1,
        is_multi_tensor=False,
    )
    test_loader = sam_training.default_sam_loader(
        raw_paths=test_img_paths,
        raw_key=None,
        label_paths=test_label_paths,
        label_key=None,
        with_segmentation_decoder=True,
        patch_shape=patch_shape,
        batch_size=args.batch_size,
        is_seg_dataset=True,
        shuffle=False,
        raw_transform=raw_transform,
        label_transform=label_transform,
        sampler=MinInstanceSampler(min_num_instances=2),
        max_sampling_attempts=1000,
        min_size=1,
        is_multi_tensor=False,
    )

    describe_batch("train", train_loader)
    describe_batch("test", test_loader)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
