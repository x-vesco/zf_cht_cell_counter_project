import argparse
from pathlib import Path
from typing import Any, List
import numpy as np
import pandas as pd
import shutil

from zf_cht_cell_counter.training.weight_adj_area import resize_patch_height_by_cell
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name, _collect_model_input_paths
from zf_cht_cell_counter.preproc.datasets import _get_spatial_hw

def compute_runtime_adjustments(
    args: argparse.Namespace,
    inf_dir: Path,
    cfg,        # PipelineCfg
) -> dict[str, Any]:
    """
    Returns a runtime dict (rt) holding adjusted parameters.
    Does NOT mutate cfg (cfg is frozen dataclasses).
    """
    # base/originals from cfg
    base_ph = cfg.geometry.patch_height or cfg.hspc.patch_height
    if base_ph is None:
        raise ValueError("patch_height missing from cfg.geometry and cfg.hspc")

    base_med = cfg.hspc.med_cell_area
    base_p95 = cfg.hspc.ninety_five_perc_area
    if base_med is None or base_p95 is None:
        raise ValueError("med_cell_area / ninety_five_perc_area missing from HSPC model meta")

    base_cht_final_dim = cfg.geometry.cht_final_dim

    rt: dict[str, Any] = {
        "adj_patch_height": int(base_ph),
        "adj_med_cell_area": float(base_med),
        "adj_p95_cell_area": float(base_p95),
        "adj_cht_final_dim": base_cht_final_dim,   # int or dict
        "hspc_post_proc_rescale": None,
    }

    # if user didn't request auto-rescale, we're done
    if args.auto_rescale_cell_area is None:
        return rt

    rt["adj_med_cell_area"] = float(args.auto_rescale_cell_area)
    rt["adj_p95_cell_area"] = rt["adj_med_cell_area"] * 1.75
    rt["adj_cht_final_dim"] = None
    return rt

def build_patches_for_splits(
    *, 
    args, inf_dir: Path, 
    cfg, 
    rt: dict[str, Any],
    ):
    gpu_mode = getattr(args, "cht_gpu_mode", "auto")
    auto_geometry_from_dir_proc = args.auto_rescale_cell_area is not None ### if auto rescale then calc on own
    
    if gpu_mode == "cpu":
        gpu_enabled = False
    elif gpu_mode == "gpu":
        gpu_enabled = True
    else:
        gpu_enabled = "auto"
    output_mode = getattr(args, "patch_output_mode", "png")
    write_patch_files = bool(getattr(args, "patch_write_files", False))
    
    large_root = inf_dir / "large"
    if large_root.exists():
        for mask_path in list(large_root.glob("*_mask.png")) + list(large_root.glob("*_mask.npy")):     
            dst = inf_dir / mask_path.name
            if not dst.exists():
                shutil.copy2(mask_path, dst)
    
    adj_cfd = rt["adj_cht_final_dim"]
    if cfg.split_small_dir and cfg.split_large_dir and isinstance(adj_cfd, dict):
        jobs = [
            (
                cfg.split_small_dir,
                "small",
                None if auto_geometry_from_dir_proc else int(adj_cfd["small"]),
            ),
            (
                cfg.split_large_dir,
                "large",
                None if auto_geometry_from_dir_proc else int(adj_cfd["large"]),
            ),        ]
        if cfg.split_between_dir and cfg.cht_between is not None:
            between_dim = adj_cfd.get("between", adj_cfd["large"])
            jobs.append(
                (
                    cfg.split_between_dir,
                    "between",
                    None if auto_geometry_from_dir_proc else int(between_dim),
                )
            )
    else:
        jobs = [("", "root", None if auto_geometry_from_dir_proc else int(adj_cfd))]

    base_ph = int(cfg.geometry.patch_height or cfg.hspc.patch_height)
    patch_height_by_split: dict[str, int] = {}
    post_proc_rescale_by_split: dict[str, int | None] = {}
    cht_final_dim_by_split: dict[str, int] = {}

    
    roi_dfs = []
    for split_name, split_key, final_dim in jobs:

        patch_height_arg = None if auto_geometry_from_dir_proc else int(rt["adj_patch_height"])      
        root = inf_dir if split_name == "" else (inf_dir / split_name)
        patch_height_used, cht_final_dim_used, roi_df = dir_image_proc_cht(
            root_dir=root,
            cht_train_dir=root / "crop_and_rotated",
            patch_dir=root / "patches",
            patch_height=int(rt["adj_patch_height"]),
            cht_final_dim=final_dim,
            preprocessing_backend=getattr(args, "cht_preprocessing_backend", "legacy"),            
            print_img=False,
            create_weight_maps=False,
            rotation_marigin=None,
            aug_type=cfg.hspc.aug_type,
            cht_rgb_to_grey=cfg.cht.rgb_to_grey,
            hspc_rgb_to_grey=cfg.hspc.rgb_to_grey,
            gpu_enabled=gpu_enabled,
            cht_worker_count=getattr(args, "cht_worker_count", 1),            
            write_patch_files=write_patch_files,
            output_mode=output_mode,
            write_crop_and_rotated=bool(getattr(args, "write_crop_and_rotated", False)),
            crop_rot_bbox_svg_dir=getattr(args, "crop_rot_bbox_svg_dir", None),
            cht_bbox_svg_dir=getattr(args, "cht_bbox_svg_dir", None),
            patch_bbox_svg_dir=getattr(args, "patch_bbox_svg_dir", None),
            patch_label_viz_dir=getattr(args, "patch_label_viz_dir", None),
            label_color_viz_dir=getattr(args, "label_color_viz_dir", None),
            label_bw_viz_dir=getattr(args, "label_bw_viz_dir", None),
            rgb_border_viz_dir=getattr(args, "rgb_border_viz_dir", None),            
            nd2_rgb_index=getattr(args, "nd2_rgb_index", None),
            cht_nd2_chan=getattr(args, "cht_nd2_chan", None),
            hspc_nd2_chan=getattr(args, "hspc_nd2_chan", None),    
        )

        patch_height_by_split[split_name or "root"] = int(patch_height_used)
        post_proc_rescale_by_split[split_name or "root"] = (
            int(patch_height_used) if int(patch_height_used) != base_ph else None
        )
        cht_final_dim_by_split[split_key] = int(cht_final_dim_used)
        roi_dfs.append(roi_df)
        
    if auto_geometry_from_dir_proc and patch_height_by_split:
        rt["adj_patch_height_by_split"] = patch_height_by_split
        rt["hspc_post_proc_rescale_by_split"] = post_proc_rescale_by_split
        rt["adj_patch_height"] = max(patch_height_by_split.values())
        rt["hspc_post_proc_rescale"] = (
            int(rt["adj_patch_height"]) if int(rt["adj_patch_height"]) != base_ph else None
        )
        if isinstance(adj_cfd, dict):
            updated_cfd = dict(adj_cfd)
            updated_cfd.update(cht_final_dim_by_split)
            rt["adj_cht_final_dim"] = updated_cfd
        elif "root" in cht_final_dim_by_split:
            rt["adj_cht_final_dim"] = int(cht_final_dim_by_split["root"])
        print(
            "Adjusted run geometry from dir_image_proc_cht: "
            f"patch_height={rt['adj_patch_height']} cht_final_dim={rt['adj_cht_final_dim']}"
        )

    roi_dfs = [df for df in roi_dfs if df is not None and len(df) > 0]
    rt["roi_meta_df"] = pd.concat(roi_dfs, ignore_index=True) if roi_dfs else None
    return rt
