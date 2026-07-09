"""Command-line wrapper for CPU-only ROI-local CHT preprocessing."""
from __future__ import annotations

import argparse
from pathlib import Path

from zf_cht_cell_counter.preproc.cht_roi_local import dir_image_proc_cht_roi_local


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only ROI-local CHT preprocessing for A/B testing.")
    parser.add_argument("--root_dir", required=True, help="Input directory containing images plus *_mask and optional *_seg.npy files.")
    parser.add_argument("--output_parent", required=True, help="Parent output directory for cht_train, patches, roi_meta.json, and optional benchmark CSV.")
    parser.add_argument("--cht_dir_name", default="cht_train", help="Name of the ROI canvas output subdirectory.")
    parser.add_argument("--patch_dir_name", default="patches", help="Name of the patch output subdirectory.")
    parser.add_argument("--no_patches", action="store_true", help="Only write ROI-local canvases and roi_meta.json.")
    parser.add_argument("--patch_height", type=int, default=None, help="Override measured patch height.")
    parser.add_argument("--cht_final_dim", type=int, default=None, help="Override measured CHT canvas width.")
    parser.add_argument("--geometry_margin_px", type=int, default=8, help="Pixel margin added after percentile/IQR geometry sizing before rounding to multiple of 16.")
    parser.add_argument("--no_weight_maps", action="store_true", help="Skip compatible *_weight.npy generation.")
    parser.add_argument("--benchmark", action="store_true", help="Write roi_benchmark.csv timing output.")
    parser.add_argument("--gpu_enabled", default="cpu", help="Must be false/cpu; GPU is intentionally unsupported by this experimental script.")
    parser.add_argument("--fish_centroid_downsample", type=float, default=0.25, help="Downsample factor for fast OpenCV fish-centroid estimation.")
    parser.add_argument("--fish_centroid_blur_ksize", type=int, default=5, help="Gaussian blur kernel size for fast fish-centroid estimation.")
    parser.add_argument("--fish_centroid_close_radius", type=int, default=2, help="Morphological close radius for fast fish-centroid estimation.")
    parser.add_argument("--fish_centroid_min_area", type=int, default=20, help="Minimum downsampled connected-component area for fish-centroid estimation.")
    parser.add_argument("--fish_centroid_method", choices=["cv2_downsampled", "skimage_legacy"], default="cv2_downsampled", help="Fish/body centroid method; legacy is for debugging only.")
    parser.add_argument("--cht_orientation_method", choices=["pca", "skimage_regionprops"], default="pca", help="Largest-CHT component orientation method.")
    parser.add_argument("--validate_orientation_against_skimage", action="store_true", help="Record PCA-vs-skimage orientation diagnostics in roi_meta.json.")
    args = parser.parse_args()

    output_parent = Path(args.output_parent).expanduser()
    output_parent.mkdir(parents=True, exist_ok=True)
    patch_dir = None if args.no_patches else output_parent / args.patch_dir_name
    dir_image_proc_cht_roi_local(
        root_dir=args.root_dir,
        cht_train_dir=output_parent / args.cht_dir_name,
        patch_dir=patch_dir,
        patch_height=args.patch_height,
        cht_final_dim=args.cht_final_dim,
        create_weight_maps=not args.no_weight_maps,
        gpu_enabled=args.gpu_enabled,
        geometry_margin_px=args.geometry_margin_px,
        benchmark=args.benchmark,
        fish_centroid_downsample=args.fish_centroid_downsample,
        fish_centroid_blur_ksize=args.fish_centroid_blur_ksize,
        fish_centroid_close_radius=args.fish_centroid_close_radius,
        fish_centroid_min_area=args.fish_centroid_min_area,
        fish_centroid_method=args.fish_centroid_method,
        cht_orientation_method=args.cht_orientation_method,
        validate_orientation_against_skimage=args.validate_orientation_against_skimage,
    )


if __name__ == "__main__":
    main()
