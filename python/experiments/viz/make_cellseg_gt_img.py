from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

def make_cellseg(gt_image_path: Path, gt_mask_path: Path, output_path: Path, seed: int = 42) -> None:
    base_img = Image.open(gt_image_path).convert("RGB")
    gt_mask = np.asarray(Image.open(gt_mask_path))

    if gt_mask.ndim == 3:
        gt_mask = gt_mask[..., 0]

    if gt_mask.shape[:2] != (base_img.height, base_img.width):
        raise ValueError(
            "Image/mask size mismatch: "
            f"image={(base_img.height, base_img.width)} mask={gt_mask.shape[:2]}"
        )

    mask_rgb = Image.fromarray(label_to_rgb(gt_mask.astype(np.int32), seed=seed), mode="RGB")

    canvas = Image.new("RGB", (base_img.width, base_img.height * 2), (0, 0, 0))
    canvas.paste(base_img, (0, 0))
    canvas.paste(mask_rgb, (0, base_img.height))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-image", type=Path, required=True, help="Path to GT image PNG.")
    parser.add_argument("--gt-mask", type=Path, required=True, help="Path to GT instance mask PNG.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: <gt-image-stem>_cellseg.png in current directory).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for label colors.")
    args = parser.parse_args()

    output = args.output or Path(f"{args.gt_image.stem}_cellseg.png")
    make_cellseg(args.gt_image, args.gt_mask, output, seed=args.seed)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
