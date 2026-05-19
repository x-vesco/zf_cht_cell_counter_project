import argparse
from pathlib import Path
from typing import Any, List
import numpy as np
from PIL import Image
import pandas as pd
import shutil

from zf_cht_cell_counter.training.weight_adj_area import resize_patch_height_by_cell
from zf_cht_cell_counter.utils.nd2_io import export_nd2_channel_mips
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name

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

    resize_output = resize_patch_height_by_cell(
        train_dir=inf_dir,
        original_ph=int(base_ph),
        original_cell_area=float(base_med),
        min_ph=int(base_ph),
        max_ph=None,
        comp_area=args.auto_rescale_cell_area,
    )

    if isinstance(resize_output, int):
        adj_ph = int(resize_output)
        adj_comp_area = float(base_med)
        adj_p95 = float(base_p95)
    elif isinstance(resize_output, (tuple, list)):
        if len(resize_output) == 1:
            adj_ph = int(resize_output[0])
            adj_comp_area = float(base_med)
            adj_p95 = float(base_p95)
        elif len(resize_output) == 3:
            adj_ph, adj_comp_area, adj_p95 = resize_output
            adj_ph = int(adj_ph)
            adj_comp_area = float(adj_comp_area)
            adj_p95 = float(adj_p95)
        else:
            raise ValueError(f"resize_patch_height_by_cell returned {len(resize_output)} items: {resize_output!r}")
    else:
        raise ValueError(f"resize_patch_height_by_cell returned unsupported type: {type(resize_output)} -> {resize_output!r}")

    rt["adj_patch_height"] = int(adj_ph)
    rt["adj_med_cell_area"] = float(adj_comp_area)
    rt["adj_p95_cell_area"] = float(adj_p95)

    # rescale hint for HSPC inference (you already used this pattern)
    rt["hspc_post_proc_rescale"] = int(adj_ph) if int(adj_ph) != int(base_ph) else None

    # if ND2 mode, you already do special dim export
    if args.hspc_nd2_chan is not None:
        rt["adj_cht_final_dim"] = export_nd2_channel_mips(
            nd2_dir=inf_dir,
            out_dir=None,
            nd2_rgb_index=args.nd2_rgb_index
        )
        return rt

    # else: compute 95th percentile max dimension + scale cht_final_dim
    widths: list[int] = []
    input_files = sorted(
        p for p in inf_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}
        and not is_blocked_model_input_name(p.name)        
        and not p.name.lower().endswith(("_mask.png", "_mask.npy", "_full.png", "_cellseg.png", "_seg.npy", "_weight.npy", "_norm.npy"))
        )

    for p in input_files:
        try:
            if p.suffix.lower() == ".npy":
                arr = np.load(p, mmap_mode="r")
                if arr.ndim == 2:
                    h, w = arr.shape
                else:
                    h, w = arr.shape[:2]
                widths.append(max(int(h), int(w)))
            else:
                with Image.open(p) as im:
                    widths.append(max(im.size))
        except Exception:
            continue

    if not widths:
        rt["adj_cht_final_dim"] = base_cht_final_dim
        return rt

    max_dim_95 = float(np.percentile(widths, 95))
    scale = float(adj_ph) / float(base_ph)

    if isinstance(base_cht_final_dim, dict):
        adj = {}
        for k, v in base_cht_final_dim.items():
            poss_adj = int(round(float(v) * scale))
            adj[k] = int(min(poss_adj, max_dim_95))
        rt["adj_cht_final_dim"] = adj
    else:
        poss_adj = int(round(float(base_cht_final_dim) * scale))
        rt["adj_cht_final_dim"] = int(min(poss_adj, max_dim_95))

    return rt

def build_patches_for_splits(*, args, inf_dir: Path, cfg, rt: dict[str, Any]):
    gpu_mode = getattr(args, "cht_gpu_mode", "auto")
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
            (cfg.split_small_dir, int(adj_cfd["small"])),
            (cfg.split_large_dir, int(adj_cfd["large"])),
        ]
        if cfg.split_between_dir and cfg.cht_between is not None:
            jobs.append((cfg.split_between_dir, int(adj_cfd["large"])))
    else:
        jobs = [("", int(adj_cfd))]

    roi_dfs = []
    for split_name, final_dim in jobs:
        root = inf_dir if split_name == "" else (inf_dir / split_name)

        _, _, roi_df = dir_image_proc_cht(
            root_dir=root,
            cht_train_dir=root / "crop_and_rotated",
            patch_dir=root / "patches",
            patch_height=int(rt["adj_patch_height"]),
            cht_final_dim=int(final_dim),
            print_img=False,
            create_weight_maps=False,
            rotation_marigin=None,
            aug_type=cfg.hspc.aug_type,
            cht_rgb_to_grey=cfg.cht.rgb_to_grey,
            hspc_rgb_to_grey=cfg.hspc.rgb_to_grey,
            gpu_enabled=gpu_enabled,
            write_patch_files=write_patch_files,
            output_mode=output_mode,  
            write_crop_and_rotated=bool(getattr(args, "write_crop_and_rotated", False)),
            nd2_rgb_index=getattr(args, "nd2_rgb_index", None),
            cht_nd2_chan=getattr(args, "cht_nd2_chan", None),
            hspc_nd2_chan=getattr(args, "hspc_nd2_chan", None),            
        )
        roi_dfs.append(roi_df)
        
    roi_dfs = [df for df in roi_dfs if df is not None and len(df) > 0]
    return pd.concat(roi_dfs, ignore_index=True) if roi_dfs else None
