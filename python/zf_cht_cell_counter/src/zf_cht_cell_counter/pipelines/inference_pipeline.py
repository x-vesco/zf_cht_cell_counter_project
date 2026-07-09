import argparse
import os
import sys
import json
import shutil
import pandas as pd
from pathlib import Path
from typing import Any, Optional, Tuple, Dict, Iterable, Union, List

  ## loading in all functions to complete pipeline
from zf_cht_cell_counter.preproc.splitting import png_train_test_part
from zf_cht_cell_counter.postproc.assemble import (
    assemble_probs_per_dir,
    assemble_prob_maps,
    rebuild_stitched_from_fullsize,
)

from zf_cht_cell_counter.deployed_loops.run import run_unet, run_split_cht_unet
from zf_cht_cell_counter.utils.file_io import (
    copy_new_dir, 
    copy_new_dir_filewise,
    _collect_model_input_paths
)
from zf_cht_cell_counter.training.weight_adj_area import resize_patch_height_by_cell

from zf_cht_cell_counter.config.model_setup import load_pipeline_cfg
from zf_cht_cell_counter.cli.gen_config import read_image_index
from zf_cht_cell_counter.cli.interactive_file_chooser import interactive_file_variable_chooser

DEBUG_FI=True
def clear_existing_cht_masks(root_dir: Path) -> int:
    """
    Remove pre-existing ``*_mask.png`` / ``*_mask.npy`` files so CHT inference always writes fresh
    predicted masks for this run.

    Returns number of deleted mask files.
    """
    root_dir = Path(root_dir).expanduser().resolve()
    if not root_dir.exists():
        return 0

    removed = 0
    for pat in ("*_mask.png", "*_mask.npy"):
        for p in root_dir.rglob(pat):
            if p.is_file():
                p.unlink()
                removed += 1
    return removed

def resolve_image_selection(args, img_dir: Path, inf_dir: Path):
    ## default as None for functions
    parse_var_df = None
    tf_df = None
    config_df = None
    tf_dict = None
    needed_exts = ("_seg.npy",) if getattr(args, "compare_inst_seg", False) else None

    if args.specify_images == "interactive":
        config, parse_var_df = interactive_file_variable_chooser(img_dir)
        tf_dict = config["files"]
    elif args.specify_images == "config":
        config = {}
        cfg_path = Path(getattr(args, "file_config_path", "") or (img_dir / "zf_counter_config.csv"))
        read_kwargs = {"sep": None, "engine": "python"} if cfg_path.suffix.lower() in {".tsv", ".txt"} else {}
        tf_df = pd.read_csv(cfg_path, **read_kwargs)
        if "useable" not in tf_df.columns and "usable" in tf_df.columns:
            tf_df = tf_df.rename(columns={"usable": "useable"})
        if "useable" not in tf_df.columns and "run" in tf_df.columns:
            tf_df = tf_df.rename(columns={"run": "useable"})
        if "file" not in tf_df.columns and "root_name" in tf_df.columns:
            tf_df = tf_df.copy()
            tf_df["file"] = tf_df["root_name"].astype(str).str.replace(r"\.(png|tif|tiff|jpe?g)$", "", regex=True) + ".png"
        if "useable" not in tf_df.columns:
            raise ValueError(
                "Config mode requires a boolean run/useable column. "
                "Rows missing a true flag are not copied."
            )
        if "file" not in tf_df.columns:
            raise ValueError(
                "Config mode requires either `file` or `root_name` column to identify images."
            )
        tf_dict = dict(zip(tf_df["file"], tf_df["useable"]))
        config["files"] = tf_dict
        if "root_name" in tf_df.columns:
            tf_df = tf_df[tf_df["root_name"].astype(str).str.lower() != "root_name"]
        if "file" in tf_df.columns:
            tf_df = tf_df[tf_df["file"].astype(str).str.lower() != "file"]
        
    if str(img_dir).endswith((".csv", ".xlsx")):
        config_df = read_image_index(index_path=str(img_dir),
                                                path_col_name="path",
                                                target_dir=inf_dir)
        copy_new_dir_filewise(tf_df=config_df, 
                              new_dir=inf_dir,
                              src_col="file_full", 
                              flag_col="useable",
                              needed_exts=needed_exts)
        config_df.to_csv(inf_dir / "config_matrix.csv", index=False)
    else:
        if not img_dir.exists() or not img_dir.is_dir():
            raise FileNotFoundError(f"The provided path '{img_dir}' is not a valid directory.")
        copy_new_dir(img_dir, inf_dir, needed_exts=needed_exts, tf_dict=tf_dict)

    return tf_dict, parse_var_df, tf_df, config_df

def run_cht_inference_cfg(args, inf_dir: Path, cfg, rt: dict[str, Any]) -> None:
    source_batch_size = getattr(args, "source_image_batch_size", args.batch_size)
    print("[DEBUG run_cht_inference_cfg] source_image_batch_size =", source_batch_size)
    
    # split case if large model exists
    if cfg.cht_large is not None:
        print("Running inference using split CHT models")

        kwargs = dict(
            root_dir=inf_dir,
            small_model_path=cfg.cht.checkpoint_path,
            large_model_path=cfg.cht_large.checkpoint_path,
            cutoff=cfg.geometry.cutoff,  # int or tuple
            small_model_rgb_to_grey=cfg.cht.rgb_to_grey,
            large_model_rgb_to_grey=cfg.cht_large.rgb_to_grey,
            small_model_aug_type=cfg.cht.aug_type,
            large_model_aug_type=cfg.cht_large.aug_type,
            nd2_chan=args.cht_nd2_chan,
            nd2_rgb_index=args.nd2_rgb_index,
            batch_size=source_batch_size,
            small_implementation=cfg.cht.architecture,
            large_implementation=cfg.cht_large.architecture,
            small_cellprob_threshold=cfg.cht.cellprob_threshold,
            large_cellprob_threshold=cfg.cht_large.cellprob_threshold,
            split_small_dir=cfg.split_small_dir,
            split_large_dir=cfg.split_large_dir,
            small_post_proc_rescale=(cfg.cht.train_dim.get("small") if isinstance(cfg.cht.train_dim, dict) else cfg.cht.train_dim),
            large_post_proc_rescale=(cfg.cht_large.train_dim.get("large") if isinstance(cfg.cht_large.train_dim, dict) else cfg.cht_large.train_dim),
        )

        if cfg.cht_between is not None:
            kwargs.update(dict(
                between_model_path=cfg.cht_between.checkpoint_path,
                between_model_rgb_to_grey=cfg.cht_between.rgb_to_grey,
                between_model_aug_type=cfg.cht_between.aug_type,
                split_between_dir=cfg.split_between_dir,
                between_implementation=cfg.cht_between.architecture,
                between_cellprob_threshold=cfg.cht_between.cellprob_threshold,
                between_post_proc_rescale=(cfg.cht_between.train_dim.get("between") if isinstance(cfg.cht_between.train_dim, dict) else cfg.cht_between.train_dim),
            ))

        run_split_cht_unet(**kwargs)
        return
      
    print(f"INDX: {args.cht_nd2_chan} {args.nd2_rgb_index}")
    # single CHT model
    run_unet(
        model_path=cfg.cht.checkpoint_path,
        root_dir=inf_dir,
        output_path=inf_dir,
        aug_type=cfg.cht.aug_type,
        rgb_to_grey=cfg.cht.rgb_to_grey,
        batch_size=source_batch_size,
        fract_cell_threshold=0.7,
        mask_type="tail",
        implementation=cfg.cht.architecture,
        save_prob_maps=False,
        cellprob_threshold=cfg.cht.cellprob_threshold,
        post_proc_rescale=cfg.cht.train_dim if isinstance(cfg.cht.train_dim, int) else None,
        nd2_chan=args.cht_nd2_chan,
        nd2_rgb_index=args.nd2_rgb_index,
    )

def _rt_value_for_split(rt: dict[str, Any], map_key: str, split_name: str, default_key: str):
    values = rt.get(map_key)
    if isinstance(values, dict):
        if split_name in values:
            return values[split_name]
        if split_name == "root" and "" in values:
            return values[""]
    return rt.get(default_key)
  
def run_hspc_for_split(
    *,
    split_root: Path,
    split_name: str,
    cht_final_dim: int,
    inf_dir: Path,
    cfg,
    rt: dict[str, Any],
    roi_meta_df: Optional[pd.DataFrame],
    args,
    ) -> Optional[Path]:

    patches_dir = split_root / "patches"
    crop_dir = split_root / "crop_and_rotated"

    if not split_root.is_dir() or not any(split_root.iterdir()):
        raise FileNotFoundError(f"Split dir missing/empty: {split_root}")
    if not patches_dir.is_dir():
        raise FileNotFoundError(f"Missing patches dir for {split_name}: {patches_dir}")
    patch_inputs = _collect_model_input_paths(str(patches_dir))
    is_combined_patch_only = str(getattr(args, "img_type", "")).strip().lower() == "combined"
    if not patch_inputs and not is_combined_patch_only:
        print(f"[run_hspc_for_split] Skipping {split_name}: no patch inputs found in {patches_dir}")
        return None
    if not patch_inputs and is_combined_patch_only:
        print(
            f"[run_hspc_for_split] Proceeding with combined patch-only HSPC despite "
            f"no model inputs found by the pre-check in {patches_dir}; run_unet will perform final input discovery."
        )
    if is_combined_patch_only and not crop_dir.is_dir():
        print(
            f"[run_hspc_for_split] Using patch directory as image_dir for combined patch-only HSPC: {patches_dir}"
        )
        crop_dir = patches_dir
    if not crop_dir.is_dir():
        if "normalize" in str(cfg.hspc.aug_type).lower():
            raise FileNotFoundError(
                f"Missing crop_and_rotated dir for {split_name}: {crop_dir}. "
                "Auto-rebuild fallback is disabled for normalize aug_type because "
                "normalized crops must come from preprocessing intermediates."
            )
            
        # Refactor support: if crop_and_rotated imds were skipped, ROI-aligned full images from source metadata/masks on demand.
        rebuilt = rebuild_stitched_from_fullsize(
            source_dir=split_root,
            target_dir=crop_dir,
            geom_config=None,
            recreate_overlap=False,
            patch_height=int(
                _rt_value_for_split(
                    rt,
                    "adj_patch_height_by_split",
                    split_name,
                    "adj_patch_height",
                )
            ),
            cht_final_dim=int(cht_final_dim),
        )
        if not crop_dir.is_dir() or not any(crop_dir.iterdir()):
            raise FileNotFoundError(
                f"Missing crop_and_rotated dir for {split_name}: {crop_dir}. "
                f"Auto-rebuild output keys: {list(rebuilt.keys())[:5]}"
            )
            
    run_unet(
        model_path=cfg.hspc.checkpoint_path,
        root_dir=patches_dir,
        output_path=inf_dir,
        aug_type=cfg.hspc.aug_type,
        rgb_to_grey=cfg.hspc.rgb_to_grey,
        med_cell_area=rt["adj_med_cell_area"],
        ninety_five_perc_area=rt["adj_p95_cell_area"],
        batch_size=getattr(args, "patch_batch_size", args.batch_size),
        fract_cell_threshold=0.7,
        mask_type="hspc",
        implementation=cfg.hspc.architecture,
        save_prob_maps=True,
        nd2_chan=args.hspc_nd2_chan,
        nd2_rgb_index=args.nd2_rgb_index,
        post_proc_rescale=_rt_value_for_split(
            rt,
            "hspc_post_proc_rescale_by_split",
            split_name,
            "hspc_post_proc_rescale",
        ),
        save_inst_maps=getattr(args, "save_inst_npy", False),
        group_hspc_patches_by_root=getattr(args, "group_hspc_patches_by_root", False),
        )

    ## stitch full-image probability maps first; optional *_inst.npy is then derived
    ## from those full maps in compare_instance_seg(save_inst_maps=True).
    ext_interest = "_probs.npy"
    assemb_val = False
    if getattr(args, "compare_inst_seg", False):
        assemb_val = True
    cellcounts_csv = assemble_probs_per_dir(
        image_dir=crop_dir,
        patch_dir=patches_dir,
        cht_final_dim=int(cht_final_dim),
        cellprob_thresholds=[cfg.hspc.cellprob_threshold],
        med_cell_area=rt["adj_med_cell_area"],
        ninety_five_perc_area=rt["adj_p95_cell_area"],
        aug_type=cfg.hspc.aug_type,
        rgb_to_grey=cfg.hspc.rgb_to_grey,
        ext_interest=ext_interest,
        save_inst_maps=bool(getattr(args, "save_inst_npy", False)),
        roi_meta_df=roi_meta_df,
        debug=True,
        validation=assemb_val,
    )

    return Path(cellcounts_csv)

def run_hspc_splits(*, 
                    args, 
                    inf_dir: Path, 
                    cfg, 
                    rt: dict[str, Any],
                    roi_meta_df: Optional[pd.DataFrame],
                    ):

    (inf_dir / "stitched").mkdir(parents=True, exist_ok=True)

    adj_cfd = rt["adj_cht_final_dim"]

    def _root_final_dim() -> int:
        if isinstance(adj_cfd, dict):
            for key in ("small", "between", "large"):
                if key in adj_cfd:
                    return int(adj_cfd[key])
            return int(next(iter(adj_cfd.values())))
        return int(adj_cfd)

    split_jobs: list[tuple[str, int]] = []
    root_patches_dir = inf_dir / "patches"
    root_patch_inputs = (
        _collect_model_input_paths(str(root_patches_dir))
        if root_patches_dir.is_dir() else []
    )
    force_root_patches = (
        str(getattr(args, "img_type", "")).strip().lower() == "combined"
        and (root_patches_dir.is_dir() or root_patches_dir.is_symlink())
    )
    if root_patch_inputs or force_root_patches:
        # Patch-only datasets, such as combined HSPC validation patches, do not
        # have CHT-derived small/large split directories. Use root-level patches
        # directly even when the loaded model config has split CHT metadata.
        split_jobs.append(("", _root_final_dim()))
    elif cfg.split_small_dir and cfg.split_large_dir and isinstance(adj_cfd, dict):
        split_jobs.append((cfg.split_small_dir, int(adj_cfd["small"])))
        split_jobs.append((cfg.split_large_dir, int(adj_cfd["large"])))
        if cfg.split_between_dir and cfg.cht_between is not None:
            split_jobs.append(
                (cfg.split_between_dir, int(adj_cfd.get("between", adj_cfd["large"])))
            )
    else:
        split_jobs.append(("", _root_final_dim()))
    dfs = []
    for split_name, final_dim in split_jobs:
        split_root = inf_dir if split_name == "" else (inf_dir / split_name)
        cellcounts_csv = run_hspc_for_split(
            split_root=split_root,
            split_name=split_name or "root",
            cht_final_dim=final_dim,
            inf_dir=inf_dir,
            cfg=cfg,
            rt=rt,
            args=args,
            roi_meta_df=roi_meta_df,
            )

        stitched_src = Path(split_root / "stitched")
        stitched_dst = Path(inf_dir) / "stitched"
        if stitched_src.is_dir() and stitched_src.resolve() != stitched_dst.resolve():
            shutil.copytree(stitched_src, stitched_dst, dirs_exist_ok=True)

        if cellcounts_csv is None or not Path(cellcounts_csv).exists() or Path(cellcounts_csv).stat().st_size == 0:
            print(f"[run_hspc_splits] Skipping empty HSPC cell-count CSV for split {split_name or 'root'}: {cellcounts_csv}")
            continue
        try:
            split_df = pd.read_csv(cellcounts_csv)
        except pd.errors.EmptyDataError:
            print(f"[run_hspc_splits] Skipping headerless/empty HSPC cell-count CSV for split {split_name or 'root'}: {cellcounts_csv}")
            continue
        if split_df.empty and len(split_df.columns) == 0:
            print(f"[run_hspc_splits] Skipping HSPC cell-count CSV with no columns for split {split_name or 'root'}: {cellcounts_csv}")
            continue
        dfs.append(split_df)

    if not dfs:
        print("[run_hspc_splits] No non-empty HSPC cell-count CSVs were produced; returning an empty DataFrame.")
        return pd.DataFrame()

    return pd.concat(dfs, ignore_index=True)

def finalize_and_export_cellcounts(
    *,
    combined_df: pd.DataFrame,
    inf_dir: Path,
    date_mm_dd_yyyy: str,
    img_dir: Path,
    specify_images: str,
    parse_var_df: Optional[pd.DataFrame] = None,
    tf_df: Optional[pd.DataFrame] = None,
    config_df: Optional[pd.DataFrame] = None,
    output_basename: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Post-processes `combined_df` by merging (interactive/config/index) metadata 
    exporting to a single final CSV into inf_dir

    Returns:
        (combined_df, exp_var)
    """
    if output_basename is None:
        output_basename = f"{inf_dir.name}_cellcounts_{date_mm_dd_yyyy}.csv"

    out_path = inf_dir / output_basename
    exp_var: Optional[str] = None

    ## reused fxn -- get stem for file names
    def _add_stem(df: pd.DataFrame, file_col: str = "file") -> pd.DataFrame:
        df = df.copy()
        df["stem"] = df[file_col].apply(lambda p: Path(p).stem if pd.notna(p) else pd.NA)
        return df

    ## nteractive merge
    if specify_images == "interactive" and isinstance(parse_var_df, pd.DataFrame) and parse_var_df.shape[1] > 2:
        combined_df2 = _add_stem(combined_df, "file")
        parse_var_df2 = _add_stem(parse_var_df, "file")
        combined_df2 = pd.merge(combined_df2, parse_var_df2, how="left", on="stem")
        combined_df2.to_csv(out_path, index=False)
        return combined_df2, exp_var

    ## config merge
    if specify_images == "config" and isinstance(tf_df, pd.DataFrame) and len(tf_df.columns) > 2:
        combined_df2 = _add_stem(combined_df, "file")
        tf_df2 = _add_stem(tf_df, "file")

        # NOTE: your original code had td_df (typo). Should be tf_df.
        combined_df2 = pd.merge(combined_df2, tf_df2, how="left", on="stem")

        # pick first metadata column beyond run/file/stem
        for col in tf_df2.columns:
            if col in {"run", "file", "stem"}:
                continue
            exp_var = col
            break

        combined_df2.to_csv(out_path, index=False)
        return combined_df2, exp_var

    # merging config w/counts
    if str(img_dir).lower().endswith((".csv", ".xlsx")) and isinstance(config_df, pd.DataFrame):
        combined_df2 = combined_df.copy()
        combined_df2["stem"] = combined_df2["file"].apply(
            lambda p: Path(p).stem if pd.notna(p) else pd.NA
        ).astype("string")

        config_df2 = config_df.copy()
        config_df2["stem"] = config_df2["file"].apply(
            lambda p: Path(p).stem if pd.notna(p) else pd.NA
        ).astype("string")

        # keeping original file-name
        config_df2 = config_df2.rename(columns={"file": "original_file"})

        combined_df2 = pd.merge(combined_df2, config_df2, how="left", on="stem")
        combined_df2 = combined_df2.drop_duplicates()

        combined_df2.to_csv(out_path, index=False)
        return combined_df2, exp_var

    # defaults to exporing as it
    combined_df.to_csv(out_path, index=False)
    return combined_df, exp_var

def compare_inst_seg_in_stitched(
    *,
    stitched_dir: Path,
    img_type: str = "stitched",
    threshold: float = 0.5,
    save_overlap_img: bool = False,
    external_counts_csv: Optional[Union[str, Path]] = None,
    external_count_root_col: Optional[str] = None,
    external_count_col: Optional[str] = None,
    count_correction_target: str = "first_fp",
    full_gt_seg_dir: Optional[Union[str, Path]] = None,
    full_gt_seg_suffix: str = "_seg.npy",
    full_gt_recursive: bool = False,
    debug: bool = False,    
):
    """
    Compare ``*_inst.npy`` predictions against ``*_seg.npy`` labels within one
    stitched directory and export per-image + summary AP/TP/FP/FN metrics.

    ``external_counts_csv`` fixes the stitched-crop edge case where objects
    counted on the original/full image disappear from the stitched crop. By
    default, missing external counts are added according to
    ``count_correction_target``. Use ``"first_fn"`` when the external count
    describes full-image ground-truth labels and missing labels should be added
    as false negatives.
    
    ``full_gt_seg_dir`` is the direct GT-mask version: counts are computed from
    full-image ``*_seg.npy`` masks and applied as ``first_fn`` corrections
    because the first compared mask is ``seg_gt``.
    """
    from zf_cht_cell_counter.eval.annotator_agreement import (
        compute_annot_agreement_two_seg_dirs,
        seg_counts_df_from_dir,
    )

    stitched_dir = Path(stitched_dir).expanduser().resolve()
    if not stitched_dir.is_dir():
        raise FileNotFoundError(f"stitched_dir does not exist: {stitched_dir}")
    if not any(stitched_dir.glob("*_inst.npy")):
        raise FileNotFoundError(f"No *_inst.npy files found in stitched_dir: {stitched_dir}")
    if not any(stitched_dir.glob("*_seg.npy")):
        raise FileNotFoundError(f"No *_seg.npy files found in stitched_dir: {stitched_dir}")

    external_counts_df = None
    if full_gt_seg_dir is not None:
        external_counts_df = seg_counts_df_from_dir(
            full_gt_seg_dir,
            seg_suffix=full_gt_seg_suffix,
            recursive=bool(full_gt_recursive),
            debug=bool(debug),
        )
        external_count_root_col = "root_name"
        external_count_col = "count_first_annotator"
        count_correction_target = "first_fn"
    elif external_counts_csv is not None:
        external_counts_path = Path(external_counts_csv).expanduser().resolve()
        if not external_counts_path.is_file():
            raise FileNotFoundError(f"external_counts_csv does not exist: {external_counts_path}")
        external_counts_df = pd.read_csv(external_counts_path)
        
    return compute_annot_agreement_two_seg_dirs(
        first_root_dir=stitched_dir,
        second_root_dir=stitched_dir,
        save_dir=stitched_dir,
        img_type=img_type,
        first_annotator_name="seg_gt",
        second_annotator_name="inst_pred",
        threshold=float(threshold),
        first_suffix="_seg.npy",
        second_suffix="_inst.npy",
        save_overlap_img=bool(save_overlap_img),
        external_counts_df=external_counts_df,
        external_count_root_col=external_count_root_col,
        external_count_col=external_count_col,
        count_correction_target=count_correction_target,
        debug=bool(debug),
    )

def correct_stitched_inst_seg_with_full_gt(
    *,
    stitched_dirs: Iterable[Union[str, Path]],
    full_gt_seg_dir: Union[str, Path],
    img_type: str = "stitched",
    threshold: float = 0.5,
    full_gt_seg_suffix: str = "_seg.npy",
    save_overlap_img: bool = False,
    full_gt_recursive: bool = False,
    debug: bool = False,          
) -> dict[Path, pd.DataFrame]:
    """
    Recompute corrected stitched instance-vs-GT comparisons for old runs.

    This helper does not rerun inference. It reads existing ``*_inst.npy`` and
    stitched ``*_seg.npy`` files from each stitched directory, counts full-image
    GT objects from ``full_gt_seg_dir``, and adds missing full-image GT objects
    as false negatives.
    """
    results: dict[Path, pd.DataFrame] = {}
    for stitched_dir in stitched_dirs:
        stitched_path = Path(stitched_dir).expanduser().resolve()
        results[stitched_path] = compare_inst_seg_in_stitched(
            stitched_dir=stitched_path,
            img_type=img_type,
            threshold=threshold,
            save_overlap_img=save_overlap_img,
            full_gt_seg_dir=full_gt_seg_dir,
            full_gt_seg_suffix=full_gt_seg_suffix,
            full_gt_recursive=bool(full_gt_recursive),
            debug=bool(debug),            
        )
    return results

def create_inst_seg_from_probs_dir(
    *,
    target_dir: Union[str, Path],
    hspc_best_json_path: Union[str, Path],
    threshold: float = 0.5,
    med_cell_area: float = 9.0,
    ninety_five_perc_area: float = 14.0,
    rgb_to_grey: str = "stdgreyconv",
    probs_suffix: str = "_probs.npy",
    mask_suffix: str = "_mask.png",
    inst_suffix: str = "_inst.npy",
    overwrite: bool = True,
) -> list[Path]:
    """
    Create instance-label maps from ``*_probs.npy`` files in a directory using
    threshold/size metadata from an HSPC best-json file.
    """
    import numpy as np
    from PIL import Image
    from zf_cht_cell_counter.postproc.segment import segment_cells_watershed_from_probs_rel

    target_dir = Path(target_dir).expanduser().resolve()
    if not target_dir.is_dir():
        raise FileNotFoundError(f"target_dir does not exist: {target_dir}")

    model_json = Path(hspc_best_json_path).expanduser().resolve()
    if not model_json.is_file():
        raise FileNotFoundError(f"hspc_best_json_path does not exist: {model_json}")

    with model_json.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    use_threshold = float(meta.get("best_threshold", meta.get("cellprob_threshold", threshold)))
    use_med = float(meta.get("med_cell_area", med_cell_area))
    use_p95 = float(meta.get("ninety_five_perc_area", ninety_five_perc_area))
    use_rgb = str(meta.get("rgb_to_grey", rgb_to_grey))
    print(
        f"[create_inst_seg_from_probs_dir] threshold={use_threshold} med={use_med} "
        f"p95={use_p95} rgb_to_grey={use_rgb}"
    )

    probs_files = sorted(target_dir.glob(f"*{probs_suffix}"))
    if not probs_files:
        raise FileNotFoundError(f"No {probs_suffix} files found in {target_dir}")

    saved_paths: list[Path] = []
    for probs_path in probs_files:
        stem = probs_path.name[: -len(probs_suffix)]
        inst_path = target_dir / f"{stem}{inst_suffix}"
        if inst_path.exists() and not overwrite:
            saved_paths.append(inst_path)
            continue

        y_probs = np.asarray(np.load(probs_path, allow_pickle=True)).squeeze()
        if y_probs.ndim != 2:
            raise ValueError(f"{probs_path.name} must be 2D after squeeze, got shape {y_probs.shape}")

        # prefer original image if present; fallback to probs map as intensity image
        img_path = target_dir / f"{stem}.png"
        if img_path.exists():
            img_np = np.asarray(Image.open(img_path))
            if img_np.ndim == 3 and img_np.shape[-1] == 4:
                img_np = img_np[..., :3]
        else:
            img_np = y_probs.astype(np.float32, copy=False)

        cht_binary_np = None
        cht_mask_path = target_dir / f"{stem}{mask_suffix}"
        if cht_mask_path.exists():
            cht_binary_np = np.asarray(Image.open(cht_mask_path).convert("L")) > 0

        _, _, fps_mask = segment_cells_watershed_from_probs_rel(
            img_np=img_np,
            y_probs=y_probs,
            cell_prob=use_threshold,
            med_cell_area=use_med,
            ninety_five_perc_area=use_p95,
            cht_binary_np=cht_binary_np,
        )
        np.save(inst_path, fps_mask.astype(np.int32, copy=False))
        saved_paths.append(inst_path)

    return saved_paths
