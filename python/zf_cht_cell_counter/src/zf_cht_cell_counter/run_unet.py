import argparse
from pathlib import Path
import sys
import os
import json
from typing import Any, Optional, Tuple, Dict
import numpy as np
from PIL import Image
import pandas as pd 

from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run a pre-trained model to quantify the number of HSPCs in a given CHT image')
    parser.add_argument('--img_dir', metavar='image_directory', type=str, default=Path.cwd(),
                        help='Image directory: All images in this directory will be evaluated')
    parser.add_argument('--img_type', metavar='image_type', type=str, choices = ["keyence", "chem_screen", "combined", "self_trained"], 
                        default="keyence",  # nargs='+',
                        help="""Currently supported trained models by training images:
                                "keyence": Runx-mCherry images (640x480) from Blaser lab microscope
                                  - denser HSPCs in CHT region / consistent orientation
                                "chem_screen": Runx-mCherry 1806 × 1753 pixels (+-449 × 454) images from chemical screening laboratory
                                  - much more spaced out with large areas of black space
                                "combined": trained on both of these directories
                                  - best to use if unsure on fit but is less effective at predicting CHT region
                                 "self_trained": provide .json of newly trained models from train_zf_counter
                                  - if planning to using this function, please keep models (_ckpt.pth) and model .json
                                    in same location or change filepaths if moved in main .json""")
    parser.add_argument('--specify_images', metavar='image_variable_specification', type=str, default="none", 
                        choices = ["interactive", "config", "none"], 
                        help="""Running mode. Valid values:
                                - interactive: interactive tool in CLI that allows for file exclusion and variable parsing
                                - config: in `img_dir`, need a zf_counter_config.csv with columns (file, run) where file is filename and run is T/F
                                  on running image ***note: no figure creation as right now does not support other variables***
                                      - this config file can be created by first running generate_config.py with --img_dir arg 
                                      - do not use this config choice unless this file has been created 
                                - none: inference will be ran on all images without figure creation      
                                  """)                                 
    parser.add_argument('--mode', metavar='mode', type=str, default="full", choices=["full", "tail"],
                        help="""Running mode. Valid values:
                                - tail: outputs just predicted CHT (img_mask.png) for each region                             
                                - full: outputs predicted CHT, and directory with HSPCs imgs, and csv of HSPC counts
                                """)                                  
    parser.add_argument('--inf_dir', metavar='inference_directory', type=str, default=(Path.cwd() / "inference"),
                        help='''Inference directory: All images will be coppied to here, with CHT and HSPC infernence
                              -cell-counts will be found at this directory''')
    parser.add_argument('--roi_dir', metavar='imagej.roi_dir', type=str, default=None,
                        help='''Directory with imageJ .roi for points of comparision if running inter-human agreement analysis without segmented cells\
                                defaults to NoneType''')
    parser.add_argument('--name_of_annotator', type=str, default="Unknown",
                        help='Name of annotator of cell-counter that created .rois')                                
    parser.add_argument('--json_path', type=str, default=Path.cwd(),
                        help='''If --img_type == "self_trained" need to provide full path to train_zebrafish_counter_mm_dd_yyyy.json 
                                      note: please make sure .json and model paths (_ckpt.pth) in this file are current if have been moved''')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size used for predictions - Larger batch sizes increase speed but need greater GPU availability')
    parser.add_argument('--cht_nd2_chan', type=int, default=None, choices = ["R", "G", "B", "GREY"], 
                        help='Channel Color ["R" (red), "G" (green), "B" (blue), or GREY] for .nd2 files for CHT tissue reporting transgene')
    parser.add_argument('--hspc_nd2_chan', type=int, default=None, choices = ["R", "G", "B", "GREY"], 
                        help='Channel Color ["R" (red), "G" (green), "B" (blue), or GREY] for .nd2 files for HSPC reporting transgene')
    parser.add_argument('--nd2_rgb_index', metavar='nd2_idx', type=str, default="GR",
                        help=("ND2 channel-to-RGB mapping (R/G/B). String length must equal ND2 channel count. "
                        "Typical 2-channel Nikon: 'GR' means GFP (ch0)→Green and mCherry (ch1)→Red."
                        ))
    parser.add_argument('--auto_rescale_cell_area', type=float, default=None,
                        help='Auto-rescale of patches and CHT region to reflect this provided median cell area')
    return parser

def resolve_image_selection(args, img_dir: Path, inf_dir: Path, utils, int_cli, gen_config):

    ## default as None for functions
    parse_var_df = None
    tf_df = None
    config_df = None
    tf_dict = None

    if args.specify_images == "interactive":
        config, parse_var_df = int_cli.interactive_file_variable_chooser(img_dir)
        tf_dict = config["files"]
    elif args.specify_images == "config":
        config = {}
        tf_df = pd.read_csv(img_dir / "zf_counter_config.csv")
        tf_dict = dict(zip(tf_df["file"], tf_df["useable"]))
        config["files"] = tf_dict

    if str(img_dir).endswith((".csv", ".xlsx")):
        config_df = gen_config.read_image_index(index_path=str(img_dir),
                                                path_col_name="path",
                                                target_dir=inf_dir)
        utils.copy_new_dir_filewise(tf_df=config_df, new_dir=inf_dir,
                                    src_col="file_full", flag_col="useable")
        config_df.to_csv(inf_dir / "config_matrix.csv", index=False)
    else:
        if not img_dir.exists() or not img_dir.is_dir():
            raise FileNotFoundError(f"The provided path '{img_dir}' is not a valid directory.")
        utils.copy_new_dir(img_dir, inf_dir, needed_exts=None, tf_dict=tf_dict)

    return tf_dict, parse_var_df, tf_df, config_df

def run_cht_inference_cfg(args, inf_dir: Path, cfg, rt: dict[str, Any], unf) -> None:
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
            batch_size=args.batch_size,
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

        unf.run_split_cht_unet(**kwargs)
        return

    # single CHT model
    unf.run_unet(
        model_path=cfg.cht.checkpoint_path,
        root_dir=inf_dir,
        output_path=inf_dir,
        aug_type=cfg.cht.aug_type,
        rgb_to_grey=cfg.cht.rgb_to_grey,
        batch_size=args.batch_size,
        fract_cell_threshold=0.7,
        mask_type="tail",
        implementation=cfg.cht.architecture,
        save_prob_maps=False,
        cellprob_threshold=cfg.cht.cellprob_threshold,
        post_proc_rescale=cfg.cht.train_dim if isinstance(cfg.cht.train_dim, int) else None,
        nd2_chan=args.cht_nd2_chan,
        nd2_rgb_index=args.nd2_rgb_index,
    )

def compute_runtime_adjustments(
    args: argparse.Namespace,
    inf_dir: Path,
    cfg,        # PipelineCfg
    utils: Any,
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

    resize_output = utils.resize_patch_height_by_cell(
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
        rt["adj_cht_final_dim"] = utils.export_nd2_channel_mips(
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
        and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        and not p.name.lower().endswith(("_mask.png", "_full.png", "_cellseg.png")
        and not is_blocked_model_input_name(p.name)
        )
    )

    for p in input_files:
        try:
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

def build_patches_for_splits(*, args, inf_dir: Path, cfg, rt: dict[str, Any], cht_proc):
    import pandas as pd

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

        _, _, roi_df = cht_proc.dir_image_proc_cht(
            root_dir=root,
            cht_train_dir=root / "crop_and_rotated",
            patch_dir=root / "patches",
            patch_height=int(rt["adj_patch_height"]),
            cht_final_dim=int(final_dim),
            print_img=False,
            create_weight_maps=False,
            rotation_marigin=None,
            aug_type=cfg.hspc.aug_type,
            rgb_to_grey=cfg.hspc.rgb_to_grey,
        )
        roi_dfs.append(roi_df)

    return pd.concat(roi_dfs, ignore_index=True) if roi_dfs else None

def run_hspc_for_split(
    *,
    split_root: Path,
    split_name: str,
    cht_final_dim: int,
    inf_dir: Path,
    cfg,
    rt: dict[str, Any],
    args,
    unf,
    cht_proc
) -> Path:
    patches_dir = split_root / "patches"
    crop_dir = split_root / "crop_and_rotated"

    if not split_root.is_dir() or not any(split_root.iterdir()):
        raise FileNotFoundError(f"Split dir missing/empty: {split_root}")
    if not patches_dir.is_dir():
        raise FileNotFoundError(f"Missing patches dir for {split_name}: {patches_dir}")
    if not crop_dir.is_dir():
        raise FileNotFoundError(f"Missing crop_and_rotated dir for {split_name}: {crop_dir}")

    unf.run_unet(
        model_path=cfg.hspc.checkpoint_path,
        root_dir=patches_dir,
        output_path=inf_dir,
        aug_type=cfg.hspc.aug_type,
        rgb_to_grey=cfg.hspc.rgb_to_grey,
        med_cell_area=rt["adj_med_cell_area"],
        ninety_five_perc_area=rt["adj_p95_cell_area"],
        batch_size=args.batch_size,
        fract_cell_threshold=0.7,
        mask_type="hspc",
        implementation=cfg.hspc.architecture,
        save_prob_maps=True,
        nd2_chan=args.hspc_nd2_chan,
        nd2_rgb_index=None,
        post_proc_rescale=rt.get("hspc_post_proc_rescale"),
    )

    cellcounts_csv = cht_proc.assemble_probs_per_dir(
        image_dir=crop_dir,
        patch_dir=patches_dir,
        cht_final_dim=int(cht_final_dim),
        validation=False,
        cellprob_thresholds=[cfg.hspc.cellprob_threshold],
        med_cell_area=rt["adj_med_cell_area"],
        ninety_five_perc_area=rt["adj_p95_cell_area"],
        aug_type=cfg.hspc.aug_type,
        rgb_to_grey=cfg.hspc.rgb_to_grey,
    )
    return Path(cellcounts_csv)

def run_hspc_splits(*, args, inf_dir: Path, cfg, rt: dict[str, Any], unf, cht_proc):
    import pandas as pd
    import shutil

    (inf_dir / "stitched").mkdir(parents=True, exist_ok=True)

    adj_cfd = rt["adj_cht_final_dim"]

    split_jobs: list[tuple[str, int]] = []
    if cfg.split_small_dir and cfg.split_large_dir and isinstance(adj_cfd, dict):
        split_jobs.append((cfg.split_small_dir, int(adj_cfd["small"])))
        split_jobs.append((cfg.split_large_dir, int(adj_cfd["large"])))
        if cfg.split_between_dir and cfg.cht_between is not None:
            split_jobs.append((cfg.split_between_dir, int(adj_cfd["large"])))
    else:
        split_jobs.append(("", int(adj_cfd)))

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
            unf=unf,
            cht_proc=cht_proc,
        )

        stitched_src = Path(split_root / "stitched")
        stitched_dst = Path(inf_dir) / "stitched"
        if stitched_src.is_dir() and stitched_src.resolve() != stitched_dst.resolve():
            shutil.copytree(stitched_src, stitched_dst, dirs_exist_ok=True)

        dfs.append(pd.read_csv(cellcounts_csv))

    return pd.concat(dfs, ignore_index=True)

def run_hspc_splits(*, args, inf_dir: Path, cfg, rt: dict[str, Any], unf, cht_proc):
    import pandas as pd
    import shutil

    (inf_dir / "stitched").mkdir(parents=True, exist_ok=True)

    adj_cfd = rt["adj_cht_final_dim"]

    split_jobs: list[tuple[str, int]] = []
    if cfg.split_small_dir and cfg.split_large_dir and isinstance(adj_cfd, dict):
        split_jobs.append((cfg.split_small_dir, int(adj_cfd["small"])))
        split_jobs.append((cfg.split_large_dir, int(adj_cfd["large"])))
        if cfg.split_between_dir and cfg.cht_between is not None:
            split_jobs.append((cfg.split_between_dir, int(adj_cfd["large"])))
    else:
        split_jobs.append(("", int(adj_cfd)))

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
            unf=unf,
            cht_proc=cht_proc,
        )

        stitched_src = Path(split_root / "stitched")
        stitched_dst = Path(inf_dir) / "stitched"
        if stitched_src.is_dir() and stitched_src.resolve() != stitched_dst.resolve():
            shutil.copytree(stitched_src, stitched_dst, dirs_exist_ok=True)

        dfs.append(pd.read_csv(cellcounts_csv))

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
    import pandas as pd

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


  ## the actual compiled commands
def cli(args: argparse.Namespace) -> int:
    import numpy as np
    import copy 
    import shutil
    import pandas as pd 
    from datetime import datetime
    
    ## loading in all functions to complete pipeline
    from . import a03_cht_patch_proc as cht_proc
    from . import a06_deployed_loops as unf
    from . import a04_utils as utils
    from . import interactive_cli as int_cli
    from . import generate_config as gen_config
    from . import model_setup
    img_dir = Path(args.img_dir).expanduser().resolve()

    ## where images will be moved and then model ran 
    ## do not want to overwrite original images
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)

    ## root directory where models are kept locally in lab
    model_root = Path('/workspace/ai_imaging_models/models')

    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")

    cfg = model_setup.load_pipeline_cfg(args)
    
    tf_dict, parse_var_df, tf_df, config_df = resolve_image_selection(
        args, img_dir, inf_dir, utils, int_cli, gen_config
    )
    
    rt = compute_runtime_adjustments(args=args, inf_dir=inf_dir, cfg=cfg, utils=utils)
    
    # run CHT segmentation
    run_cht_inference_cfg(args=args, inf_dir=inf_dir, cfg=cfg, rt=rt, unf=unf)

    if args.mode == "full":
        roi_df = build_patches_for_splits(args=args, inf_dir=inf_dir, cfg=cfg, rt=rt, cht_proc=cht_proc)
    
        combined_df = run_hspc_splits(args=args, inf_dir=inf_dir, cfg=cfg, rt=rt, unf=unf, cht_proc=cht_proc)
    
        combined_df, exp_var = finalize_and_export_cellcounts(
            combined_df=combined_df,
            inf_dir=inf_dir,
            date_mm_dd_yyyy=date_mm_dd_yyyy,
            img_dir=img_dir,
            specify_images=args.specify_images,
            parse_var_df=parse_var_df,
            tf_df=tf_df,
            config_df=config_df,
        )
    
        if args.roi_dir is not None:
            roi_dir = Path(args.roi_dir).expanduser().resolve()
            assert roi_dir.exists(), f".roi dir provided but not found: {roi_dir}"
    
            utils.compute_annot_agreement_hungarian(
                roi_dir=str(roi_dir),
                root_dir=str(inf_dir / "stitched"),
                simp_npy=False,
                name_of_annotator=args.name_of_annotator,
                print_overlap_img=True,
                min_pos_dis=3,
                med_cell_area = rt["adj_med_cell_area"], 
                ninety_five_perc_area = rt["adj_p95_cell_area"],
                rgb_to_grey = cfg.hspc.rgb_to_grey,
                aug_type = cfg.hspc.aug_type,
                cht_rot_df=roi_df,
                ground_truth="roi_dir",
                save_dir="root_dir"
            )
    
    return 0 ## ensures ran               
          
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

### supports both main function and and python - .py running 
if __name__ == "__main__":
    raise SystemExit(main())
