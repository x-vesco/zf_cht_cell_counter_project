"""Compare legacy full-rotation and ROI-local CHT preprocessing geometry.

Run this after preprocessing the same input folder with both pipelines.  The
utility reads matching ``*_mask.png`` / ``*_mask.npy`` files from each
``cht_train`` directory, measures the foreground ROI geometry in each output,
and writes a CSV report with legacy-vs-new deltas.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.preproc.cht_roi_local import dir_image_proc_cht_roi_local


def _resolve_cht_dir(path: str | Path, *, cht_dir_name: str = "cht_train") -> Path:
    p = Path(path).expanduser()
    if p.name == cht_dir_name or any(p.glob("*_mask.png")) or any(p.glob("*_mask.npy")):
        return p
    return p / cht_dir_name


def _load_mask(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
    else:
        arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return np.asarray(arr) > 0


def _mask_files(cht_dir: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for suffix in ("_mask.png", "_mask.npy"):
        for path in cht_dir.glob(f"*{suffix}"):
            files[path.name[: -len(suffix)]] = path
    return files


def _bbox_stats(mask: np.ndarray) -> dict[str, Any]:
    ys, xs = np.where(mask > 0)
    h, w = mask.shape[:2]
    if xs.size == 0:
        return {
            "canvas_height": int(h),
            "canvas_width": int(w),
            "foreground_pixels": 0,
            "bbox_min_x": None,
            "bbox_min_y": None,
            "bbox_max_x": None,
            "bbox_max_y": None,
            "bbox_width": 0,
            "bbox_height": 0,
            "bbox_center_x": None,
            "bbox_center_y": None,
            "centroid_x": None,
            "centroid_y": None,
            "long_axis_horizontal": False,
        }

    min_x = int(xs.min())
    max_x = int(xs.max())
    min_y = int(ys.min())
    max_y = int(ys.max())
    bbox_width = int(max_x - min_x + 1)
    bbox_height = int(max_y - min_y + 1)
    return {
        "canvas_height": int(h),
        "canvas_width": int(w),
        "foreground_pixels": int(xs.size),
        "bbox_min_x": min_x,
        "bbox_min_y": min_y,
        "bbox_max_x": max_x,
        "bbox_max_y": max_y,
        "bbox_width": bbox_width,
        "bbox_height": bbox_height,
        "bbox_center_x": float((min_x + max_x) / 2.0),
        "bbox_center_y": float((min_y + max_y) / 2.0),
        "centroid_x": float(xs.mean()),
        "centroid_y": float(ys.mean()),
        "long_axis_horizontal": bool(bbox_width >= bbox_height),
    }


def _prefixed(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def _safe_diff(new_value: Any, legacy_value: Any) -> Optional[float]:
    if new_value is None or legacy_value is None:
        return None
    return float(new_value) - float(legacy_value)


def _load_new_meta(roi_local_parent: Path) -> dict[str, dict[str, Any]]:
    meta_path = roi_local_parent / "roi_meta.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {row["root_name"]: row for row in meta.get("images", []) if "root_name" in row}


def _load_legacy_meta(path: Optional[str | Path]) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Legacy metadata file not found: {p}")
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data.get("images", data) if isinstance(data, dict) else data
        return {row["root_name"]: row for row in rows if isinstance(row, dict) and "root_name" in row}
    with p.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["root_name"]: row for row in reader if row.get("root_name")}


def compare_roi_geometry(
    legacy_parent: str | Path,
    roi_local_parent: str | Path,
    output_csv: str | Path,
    *,
    legacy_roi_meta: Optional[str | Path] = None,
    cht_dir_name: str = "cht_train",
    comparison_label: str = "roi_local",
) -> list[dict[str, Any]]:
    """Compare matching legacy/new CHT masks and write ROI geometry deltas.

    The two preprocessors intentionally produce different ROI semantics: the
    legacy path writes a square, fixed-size crop, while ROI-local writes a CHT
    region canvas whose width and height are sized independently.  The report
    therefore records raw deltas as diagnostics, but also annotates the box
    type so callers do not treat mismatched canvas dimensions as regressions by
    themselves.
    """
    legacy_cht_dir = _resolve_cht_dir(legacy_parent, cht_dir_name=cht_dir_name)
    new_cht_dir = _resolve_cht_dir(roi_local_parent, cht_dir_name=cht_dir_name)
    legacy_masks = _mask_files(legacy_cht_dir)
    new_masks = _mask_files(new_cht_dir)
    new_meta = _load_new_meta(new_cht_dir.parent)
    legacy_meta = _load_legacy_meta(legacy_roi_meta)

    rows: list[dict[str, Any]] = []
    for root_name in sorted(set(legacy_masks) | set(new_masks)):
        row: dict[str, Any] = {
            "comparison_label": comparison_label,          
            "root_name": root_name,
            "matched": root_name in legacy_masks and root_name in new_masks,
            "legacy_box_type": "square_fixed_legacy_crop",
            "new_box_type": "cht_region_roi_local_canvas",
            "box_semantics_match": False,
            "geometry_delta_interpretation": (
                "diagnostic_only: legacy masks are square crops; ROI-local masks are CHT-region canvases"
            ),            
            "legacy_mask_path": str(legacy_masks[root_name]) if root_name in legacy_masks else None,
            "new_mask_path": str(new_masks[root_name]) if root_name in new_masks else None,
        }
        if root_name in legacy_masks:
            row.update(_prefixed("legacy", _bbox_stats(_load_mask(legacy_masks[root_name]))))
        if root_name in new_masks:
            row.update(_prefixed("new", _bbox_stats(_load_mask(new_masks[root_name]))))
        if row["matched"]:
            row.update({
                "canvas_height_delta_new_minus_legacy": _safe_diff(row.get("new_canvas_height"), row.get("legacy_canvas_height")),
                "canvas_width_delta_new_minus_legacy": _safe_diff(row.get("new_canvas_width"), row.get("legacy_canvas_width")),
                "bbox_height_delta_new_minus_legacy": _safe_diff(row.get("new_bbox_height"), row.get("legacy_bbox_height")),
                "bbox_width_delta_new_minus_legacy": _safe_diff(row.get("new_bbox_width"), row.get("legacy_bbox_width")),
                "bbox_center_x_delta_new_minus_legacy": _safe_diff(row.get("new_bbox_center_x"), row.get("legacy_bbox_center_x")),
                "bbox_center_y_delta_new_minus_legacy": _safe_diff(row.get("new_bbox_center_y"), row.get("legacy_bbox_center_y")),
                "foreground_pixel_ratio_new_over_legacy": (
                    float(row["new_foreground_pixels"]) / max(float(row["legacy_foreground_pixels"]), 1.0)
                    if row.get("new_foreground_pixels") is not None and row.get("legacy_foreground_pixels") is not None
                    else None
                ),
                "long_axis_horizontal_changed": row.get("new_long_axis_horizontal") != row.get("legacy_long_axis_horizontal"),
                "legacy_canvas_is_square": row.get("legacy_canvas_height") == row.get("legacy_canvas_width"),
                "new_canvas_is_square": row.get("new_canvas_height") == row.get("new_canvas_width"),
                "new_canvas_area_ratio_over_legacy": (
                    (float(row["new_canvas_height"]) * float(row["new_canvas_width"]))
                    / max(float(row["legacy_canvas_height"]) * float(row["legacy_canvas_width"]), 1.0)
                    if row.get("new_canvas_height") is not None and row.get("new_canvas_width") is not None
                    and row.get("legacy_canvas_height") is not None and row.get("legacy_canvas_width") is not None
                    else None
                ),                
            })
        if root_name in new_meta:
            meta_row = new_meta[root_name]
            validation = meta_row.get("validation") or {}
            row.update({
                "new_meta_rot_angle_deg": meta_row.get("rot_angle_deg"),
                "new_meta_rotated_width": meta_row.get("rotated_width"),
                "new_meta_rotated_height": meta_row.get("rotated_height"),
                "new_meta_extent_method": meta_row.get("extent_method"),
                "new_meta_fish_centroid_downsample_requested": meta_row.get("fish_centroid_downsample_requested"),
                "new_meta_fish_centroid_scale_x": meta_row.get("fish_centroid_scale_x"),
                "new_meta_fish_centroid_scale_y": meta_row.get("fish_centroid_scale_y"),
                "new_meta_roi_center_method": meta_row.get("roi_center_method"),                
                "new_meta_cht_foreground_fraction_retained": validation.get("cht_foreground_fraction_retained"),
                "new_meta_hspc_missing_label_count": validation.get("hspc_missing_label_count"),
            })
        if root_name in legacy_meta:
            meta_row = legacy_meta[root_name]
            row.update({
                "legacy_meta_rot_angle_deg": meta_row.get("rot_angle_deg"),
                "legacy_meta_center_r": meta_row.get("center_r"),
                "legacy_meta_center_c": meta_row.get("center_c"),
                "legacy_meta_patch_height": meta_row.get("patch_height"),
                "legacy_meta_cht_final_dim": meta_row.get("cht_final_dim"),
            })
        rows.append(row)

    output_csv = Path(output_csv).expanduser()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_legacy_and_roi_local_comparison(
    root_dir: str | Path,
    legacy_output_parent: str | Path,
    roi_local_output_parent: str | Path,
    output_csv: str | Path,
    *,
    rgb_to_grey: str = "pick_red",
    cht_dir_name: str = "cht_train",
    patch_dir_name: str = "patches",
    patch_height: Optional[int] = None,
    cht_final_dim: Optional[int] = None,
    create_patches: bool = True,
    create_weight_maps: bool = True,
    output_mode: str = "png",
    geometry_margin_px: int = 8,
    benchmark: bool = False,
    legacy_gpu_enabled: Any = "cpu",
    fish_centroid_downsample: float = 0.5,
    roi_local_fullres_output_parent: Optional[str | Path] = None,    
) -> list[dict[str, Any]]:
    """Run both preprocessors into separate parents, then compare ROI geometry.

    Defaults ``rgb_to_grey`` to ``"pick_red"`` for both the legacy and
    ROI-local preprocessors so the A/B comparison uses the same channel
    selection unless the caller explicitly overrides it.
    """
    root_dir = Path(root_dir).expanduser()
    legacy_output_parent = Path(legacy_output_parent).expanduser()
    roi_local_output_parent = Path(roi_local_output_parent).expanduser()
    legacy_output_parent.mkdir(parents=True, exist_ok=True)
    roi_local_output_parent.mkdir(parents=True, exist_ok=True)

    legacy_cht_dir = legacy_output_parent / cht_dir_name
    legacy_patch_dir = legacy_output_parent / patch_dir_name if create_patches else None
    roi_local_cht_dir = roi_local_output_parent / cht_dir_name
    roi_local_patch_dir = roi_local_output_parent / patch_dir_name if create_patches else None

    _legacy_patch_height, _legacy_cht_final_dim, legacy_roi_meta = dir_image_proc_cht(
        root_dir=str(root_dir),
        cht_train_dir=str(legacy_cht_dir),
        patch_dir=(None if legacy_patch_dir is None else str(legacy_patch_dir)),
        patch_height=patch_height,
        cht_final_dim=cht_final_dim,
        create_weight_maps=create_weight_maps,
        gpu_enabled=legacy_gpu_enabled,
        output_mode=output_mode,
        rgb_to_grey=rgb_to_grey,
        cht_rgb_to_grey=rgb_to_grey,
        hspc_rgb_to_grey=rgb_to_grey,
    )

    legacy_roi_meta_path = None
    if legacy_roi_meta is not None:
        legacy_roi_meta_path = legacy_output_parent / "legacy_roi_meta.csv"
        legacy_roi_meta.to_csv(legacy_roi_meta_path, index=False)

    dir_image_proc_cht_roi_local(
        root_dir=root_dir,
        cht_train_dir=roi_local_cht_dir,
        patch_dir=roi_local_patch_dir,
        patch_height=patch_height,
        cht_final_dim=cht_final_dim,
        create_weight_maps=create_weight_maps,
        gpu_enabled=False,
        geometry_margin_px=geometry_margin_px,
        benchmark=benchmark,
        fish_centroid_downsample=fish_centroid_downsample,        
        output_mode=output_mode,
        rgb_to_grey=rgb_to_grey,
        cht_rgb_to_grey=rgb_to_grey,
        hspc_rgb_to_grey=rgb_to_grey,
    )

    rows = compare_roi_geometry(
        legacy_output_parent,
        roi_local_output_parent,
        output_csv,
        legacy_roi_meta=legacy_roi_meta_path,
        cht_dir_name=cht_dir_name,
        comparison_label=f"roi_local_downsample_{float(fish_centroid_downsample):g}",        
    )

    if roi_local_fullres_output_parent is not None:
        roi_local_fullres_output_parent = Path(roi_local_fullres_output_parent).expanduser()
        roi_local_fullres_output_parent.mkdir(parents=True, exist_ok=True)
        fullres_cht_dir = roi_local_fullres_output_parent / cht_dir_name
        fullres_patch_dir = roi_local_fullres_output_parent / patch_dir_name if create_patches else None
        dir_image_proc_cht_roi_local(
            root_dir=root_dir,
            cht_train_dir=fullres_cht_dir,
            patch_dir=fullres_patch_dir,
            patch_height=patch_height,
            cht_final_dim=cht_final_dim,
            create_weight_maps=create_weight_maps,
            gpu_enabled=False,
            geometry_margin_px=geometry_margin_px,
            benchmark=benchmark,
            fish_centroid_downsample=1.0,
            output_mode=output_mode,
            rgb_to_grey=rgb_to_grey,
            cht_rgb_to_grey=rgb_to_grey,
            hspc_rgb_to_grey=rgb_to_grey,
        )
        fullres_rows = compare_roi_geometry(
            legacy_output_parent,
            roi_local_fullres_output_parent,
            output_csv,
            legacy_roi_meta=legacy_roi_meta_path,
            cht_dir_name=cht_dir_name,
            comparison_label="roi_local_no_downsampling",
        )
        rows.extend(fullres_rows)
        fieldnames = sorted({key for row in rows for key in row.keys()})
        with Path(output_csv).expanduser().open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return rows
  
def main() -> None:
    parser = argparse.ArgumentParser(description="Run and/or compare legacy and ROI-local CHT ROI geometry.")
    parser.add_argument("--root_dir", default=None, help="Input directory. If provided, run both preprocessors before comparing.")
    parser.add_argument("--legacy_output_parent", default=None, help="Output parent for a new legacy run.")
    parser.add_argument("--roi_local_output_parent", default=None, help="Output parent for a new ROI-local run.")
    parser.add_argument("--roi_local_fullres_output_parent", default=None, help="Optional output parent for a second ROI-local run with fish-centroid downsampling disabled (downsample=1.0).")    
    parser.add_argument("--legacy_parent", default=None, help="Existing legacy output parent, or its cht_train directory, for compare-only mode.")
    parser.add_argument("--roi_local_parent", default=None, help="Existing ROI-local output parent, or its cht_train directory, for compare-only mode.")
    parser.add_argument("--output_csv", required=True, help="CSV report path to write.")
    parser.add_argument("--legacy_roi_meta", default=None, help="Optional CSV/JSON legacy roi metadata for compare-only mode.")
    parser.add_argument("--cht_dir_name", default="cht_train", help="CHT canvas directory name under each output parent.")
    parser.add_argument("--patch_dir_name", default="patches", help="Patch directory name under each output parent for combined run mode.")
    parser.add_argument("--no_patches", action="store_true", help="In combined run mode, skip patch directory generation for both behaviors.")
    parser.add_argument("--no_weight_maps", action="store_true", help="In combined run mode, skip weight map generation for both behaviors.")
    parser.add_argument("--patch_height", type=int, default=None, help="Optional patch-height override passed to both preprocessors.")
    parser.add_argument("--cht_final_dim", type=int, default=None, help="Optional CHT-width override passed to both preprocessors.")
    parser.add_argument("--geometry_margin_px", type=int, default=8, help="ROI-local geometry margin in combined run mode.")
    parser.add_argument("--fish_centroid_downsample", type=float, default=0.5, help="ROI-local fish-centroid downsample factor for the primary combined run. Use 1.0 for no downsampling.")    
    parser.add_argument("--benchmark", action="store_true", help="Write ROI-local benchmark output in combined run mode.")
    parser.add_argument("--output_mode", choices=["png", "npy"], default="png", help="Output mode passed to both preprocessors in combined run mode.")
    parser.add_argument("--rgb_to_grey", default="pick_red", help="Channel conversion passed to both behaviors; defaults to pick_red.")
    parser.add_argument("--legacy_gpu_enabled", default="cpu", help="GPU mode passed only to the legacy preprocessor; ROI-local is always CPU-only.")
    args = parser.parse_args()

    combined_requested = any(
        value is not None
        for value in (args.root_dir, args.legacy_output_parent, args.roi_local_output_parent)
    )
    if combined_requested:
        missing = [
            name
            for name, value in (
                ("--root_dir", args.root_dir),
                ("--legacy_output_parent", args.legacy_output_parent),
                ("--roi_local_output_parent", args.roi_local_output_parent),
            )
            if value is None
        ]
        if missing:
            raise ValueError(f"Combined run mode requires {', '.join(missing)}.")
        rows = run_legacy_and_roi_local_comparison(
            args.root_dir,
            args.legacy_output_parent,
            args.roi_local_output_parent,
            args.output_csv,
            rgb_to_grey=args.rgb_to_grey,
            cht_dir_name=args.cht_dir_name,
            patch_dir_name=args.patch_dir_name,
            patch_height=args.patch_height,
            cht_final_dim=args.cht_final_dim,
            create_patches=not args.no_patches,
            create_weight_maps=not args.no_weight_maps,
            output_mode=args.output_mode,
            geometry_margin_px=args.geometry_margin_px,
            benchmark=args.benchmark,
            legacy_gpu_enabled=args.legacy_gpu_enabled,
            fish_centroid_downsample=args.fish_centroid_downsample,
            roi_local_fullres_output_parent=args.roi_local_fullres_output_parent,            
        )
    else:
        if args.legacy_parent is None or args.roi_local_parent is None:
            raise ValueError("Compare-only mode requires --legacy_parent and --roi_local_parent.")
        rows = compare_roi_geometry(
            args.legacy_parent,
            args.roi_local_parent,
            args.output_csv,
            legacy_roi_meta=args.legacy_roi_meta,
            cht_dir_name=args.cht_dir_name,
        )

    matched = sum(1 for row in rows if row.get("matched"))
    print(f"Wrote {len(rows)} ROI comparison rows ({matched} matched image roots) to {args.output_csv}")


if __name__ == "__main__":
    main()
