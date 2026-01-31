import argparse
from pathlib import Path
import sys
import os
import json
from typing import Any, Optional, Tuple, Dict
import numpy as np
from PIL import Image
import pandas as pd 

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

@dataclass
class RuntimeChanges:
    adj_patch_height: int
    adj_med_cell_area: float
    adj_p95_cell_area: float
    adj_cht_final_dim: Union[int, Dict[str, int]]  # supports split
    
def load_cfg_from_img_type(
    args: argparse.Namespace,
    *,
    model_root: Path,
    utils: Any,
    hf_id: str = "x-vesco",
    hf_repo: str = "zf_cell_counter",
) -> dict[str, Any]:
    """
    Creates dictionary of important variables based on img_type.
    Also resolves model checkpoint paths (HF presets or self_trained JSON).
    """
    cfg: dict[str, Any] = dict(
        # names (HF presets)
        cht_model_name=None,
        hspc_model_name=None,
        between_cht_name=None,
        large_cht_model_name=None,

        # resolved paths (what downstream should use)
        cht_model_path=None,
        hspc_model_path=None,
        between_cht_path=None,
        large_cht_model_path=None,

        # architectures / split settings
        cht_model_arch=None,
        hspc_model_arch=None,
        large_cht_model_arch=None,
        between_model_arch=None,

        split_small_dir=None,
        split_large_dir=None,
        split_between_dir=None,

        cutoff=None,
        hspc_cellprob_threshold=None,
        small_cht_cellprob_threshold=None,
        large_cht_cellprob_threshold=None,
        between_cht_cellprob_threshold=None,

        cht_aug_type=None,
        hspc_aug_type=None,
        cht_rgb_to_grey=None,
        hspc_rgb_to_grey=None,
        between_cht_rgb_to_grey=None,
        between_cht_aug_type=None,

        patch_height=None,
        cht_final_dim=None,
        med_cell_area=None,
        ninety_five_perc_area=None,
    )
    
    def load_json_verbose(args) -> Dict[str, Any]:
        json_path = Path(args.json_path).expanduser().resolve()
        if json_path.suffix.lower() != ".json":
            raise ValueError(f"json_path must point to a .json file, got: {json_path}")
    
        with json_path.open("r", encoding="utf-8") as f:
            meta_dict = json.load(f)
    
        return meta_dict

    # -------------------- presets --------------------
    ## JSON_PATH for full approach -- not CHT or HSPC spec model 
    if args.img_type == "keyence":
        json_name = "KEYENCE_CHANGE"
    elif args.img_type == "chem_screen":
        json_name = "CHEM_SCREEN_CHANGE"
    elif args.img_type == "self_trained":
        json_name = args.json_path
    elif args.img_type == "combined":
        keyence_json_name = "KEYENCE_CHANGE"
        chem_screen_json_name = "CHEM_SCREEN_CHANGE"
    else:
        raise ValueError('img_type arg {args.img_type} not supported: Supports {parser._option_string_actions["--img_type"]}')

    # -------------------- presets --------------------
    if args.img_type == "keyence":
        cfg.update(dict(
            cht_model_name="keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth",
            hspc_model_name="stdgreyconv_original_08_06_2025_keyence_training_imgs_weight_hspc_ckpt.pth",
            cht_model_arch="Unet",
            hspc_model_arch="Unet",
            cht_aug_type="original",
            cht_rgb_to_grey="stdgreyconv",
            hspc_aug_type="original",
            hspc_rgb_to_grey="stdgreyconv",
            patch_height=96,
            cht_final_dim=640,
            train_dim=640,
            med_cell_area=9.239933101762512,
            ninety_five_perc_area=14.0,
            small_cht_cellprob_threshold=0.60,
            hspc_cellprob_threshold=0.50, ## PLACEHOLDER UNTIL TESTING RAN
        ))

    elif args.img_type == "chem_screen":
        cfg.update(dict(
            cht_model_name="stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth",
            large_cht_model_name="stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth",
            hspc_model_name="stdgreyconv_original_08_05_2025_chem_screen_weight_ckpt.pth",
            cht_model_arch="Unet",
            large_cht_model_arch="Unet",
            hspc_model_arch="Unet",
            cht_aug_type="original",
            cht_rgb_to_grey="stdgreyconv",
            hspc_aug_type="original",
            hspc_rgb_to_grey="stdgreyconv",
            patch_height=128,
            cht_final_dim=1286,
            train_dim={"small": 2048, "large": 3104},
            med_cell_area=10.580242861831309,
            ninety_five_perc_area=18.0,
            cutoff=2048,
            small_cht_cellprob_threshold=0.85,
            large_cht_cellprob_threshold=0.80,
            hspc_cellprob_threshold=0.50, ## PLACEHOLDER UNTIL TESTING RAN
        ))

    elif args.img_type == "combined":
        cfg.update(dict(
            cht_model_name="keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth",
            between_cht_name="stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth",
            large_cht_model_name="stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth",
            hspc_model_name="stdgreyconv_original_08_13_2025_comb_cs_stch_weight_hspc_ckpt.pth",
            cht_model_arch="Unet",
            between_model_arch="Unet",
            large_cht_model_arch="Unet",
            hspc_model_arch="Unet",
            cht_aug_type="original",
            cht_rgb_to_grey="stdgreyconv",
            between_cht_rgb_to_grey="stdgreyconv",
            between_cht_aug_type="original",
            hspc_rgb_to_grey="stdgreyconv",
            hspc_aug_type="original",
            patch_height=128,
            cht_final_dim={"small": 640, "large": 1286},
            train_dim={"small": 640, "between": 2048, "large": 3104},
            med_cell_area=9.910088,
            ninety_five_perc_area=16.0,
            cutoff=(640, 2048),
            small_cht_cellprob_threshold=0.60,
            between_cht_cellprob_threshold=0.85,
            large_cht_cellprob_threshold=0.80,
            hspc_cellprob_threshold=0.50, ## PLACEHOLDER UNTIL TESTING RAN
            split_small_dir="small",
            split_large_dir="large",
            split_between_dir="between",
        ))
        
    # -------------------- self_trained --------------------
 ## if args.img_type in ["keyence", "chem_screen", "self_trained"]:
 
    elif args.img_type =="self_trained":

        ## load in the dictionary !!
        if args.img_type in ["keyence", "chem_screen"]:
            args.json_path = utils.get_model_path(json_name, model_root, hf_id, hf_repo)
        meta_dict = load_json_verbose(args)
        
        # primary models
        cfg["cht_model_path"] = Path(meta_dict["cht_model"]["checkpoint_path"]).expanduser().resolve()
        cfg["hspc_model_path"] = Path(meta_dict["hspc_model"]["checkpoint_path"]).expanduser().resolve()

        cfg["small_cht_cellprob_threshold"] = meta_dict["cht_model"]["cellprob_threshold"]
        cfg["hspc_cellprob_threshold"] = meta_dict["hspc_model"]["cellprob_threshold"]
        
        cfg["cht_model_arch"] = meta_dict["cht_model"]["architecture"]
        cfg["hspc_model_arch"] = meta_dict["hspc_model"]["architecture"]

        cfg["cht_aug_type"] = meta_dict["cht_model"]["aug_type"]
        cfg["cht_rgb_to_grey"] = meta_dict["cht_model"]["rgb_to_grey"]
        cfg["hspc_aug_type"] = meta_dict["hspc_model"]["aug_type"]
        cfg["hspc_rgb_to_grey"] = meta_dict["hspc_model"]["rgb_to_grey"]

        cfg["patch_height"] = meta_dict["patch_height"]
        cfg["med_cell_area"] = meta_dict["med_cell_area"]
        cfg["ninety_five_perc_area"] = meta_dict["ninety_five_perc_area"]
        cfg["cutoff"] = meta_dict.get("cutoff")
        
        # optional large CHT model
        if meta_dict.get("cht_model_large", {}).get("used"):
            cfg["large_cht_train_dim"] = meta_dict["cht_model_large"]["train_dim"]
            cfg["large_cht_model_path"] = Path(meta_dict["cht_model_large"]["checkpoint_path"]).expanduser().resolve()
            cfg["large_cht_model_arch"] = meta_dict["cht_model_large"]["architecture"]
            cfg["large_cht_cellprob_threshold"] = meta_dict["cht_model_large"]["cellprob_threshold"]
            cfg["split_small_dir"] = "small"
            cfg["split_large_dir"] = "large"
            cfg["cht_final_dim"] = {"small": meta_dict["cht_model"]["cht_final_dim"], "large": meta_dict["cht_model_large"]["cht_final_dim"]}
            cfg["train_dim"] = {"small": meta_dict["cht_model"]["train_dim"], "large": meta_dict["cht_model_large"]["train_dim"]}
            
        else:
            cfg["cht_final_dim"] = meta_dict["cht_final_dim"]
            cfg["train_dim"] = meta_dict["cht_model"]["train_dim"]
            
        return cfg  ## self-trained has paths in .json
    else:
        raise ValueError(f"Argument --img_type is invalid: {args.img_type}")

    # all models should have CHT and HSPC model -- this allows others to download our models
    cfg["cht_model_path"] = utils.get_model_path(cfg["cht_model_name"], model_root, hf_id, hf_repo)
    cfg["hspc_model_path"] = utils.get_model_path(cfg["hspc_model_name"], model_root, hf_id, hf_repo)

    if cfg.get("between_cht_name"):
        cfg["between_cht_path"] = utils.get_model_path(cfg["between_cht_name"], model_root, hf_id, hf_repo)

    if cfg.get("large_cht_model_name"):
        cfg["large_cht_model_path"] = utils.get_model_path(cfg["large_cht_model_name"], model_root, hf_id, hf_repo)

    return cfg
  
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


def run_cht_inference_cfg(args, inf_dir: Path, cfg: dict[str, Any], unf) -> None:
    if cfg.get("large_cht_model_path") is not None:
        print("Running inference using two different CHT models")

        ## all variables for split approach
        kwargs = dict(
            root_dir=inf_dir,
            small_model_path=cfg["cht_model_path"],
            large_model_path=cfg["large_cht_model_path"],
            cutoff=cfg["cutoff"],
            small_model_rgb_to_grey=cfg["cht_rgb_to_grey"],
            large_model_rgb_to_grey=cfg["cht_rgb_to_grey"],
            small_model_aug_type=cfg["cht_aug_type"],
            large_model_aug_type=cfg["cht_aug_type"],
            batch_size=args.batch_size,
            small_implementation=cfg["cht_model_arch"],
            large_implementation=cfg["large_cht_model_arch"],
            small_cellprob_threshold=cfg["small_cht_cellprob_threshold"],
            large_cellprob_threshold=cfg["large_cht_cellprob_threshold"],
            split_small_dir=cfg.get("split_small_dir"),
            split_large_dir=cfg.get("split_large_dir"),
            small_post_proc_rescale = cfg.get("train_dim", {}).get("small"),
            large_post_proc_rescale = cfg.get("train_dim", {}).get("large"),
        )

        # adding between-model params if present
        if cfg.get("between_cht_path") is not None:
            kwargs.update(dict(
                between_model_path=cfg["between_cht_path"],
                between_model_rgb_to_grey=cfg.get("between_cht_rgb_to_grey"),
                between_model_aug_type=cfg.get("between_cht_aug_type"),
                split_between_dir=cfg.get("split_between_dir"),
                between_implementation=cfg.get("between_model_arch"),
                between_cellprob_threshold=cfg.get("between_cht_cellprob_threshold"),
                between_post_proc_rescale = cfg.get("train_dim", {}).get("between"),
            ))

        unf.run_split_cht_unet(**kwargs)
        return

    # any single model -- like Keyence model
    unf.run_unet(
        model_path=cfg["cht_model_path"],
        root_dir=inf_dir,
        output_path=inf_dir,
        aug_type=cfg["cht_aug_type"],
        rgb_to_grey=cfg["cht_rgb_to_grey"],
        batch_size=args.batch_size,
        fract_cell_threshold=0.7,
        mask_type="tail",
        implementation=cfg["cht_model_arch"],
        save_prob_maps=False,
        cellprob_threshold=cfg["small_cht_cellprob_threshold"],
        post_proc_rescale=cfg["train_dim"],
        nd2_chan=args.cht_nd2_chan,
        nd2_rgb_index=args.nd2_rgb_index,
    )
    

def preproc_hspc_wrapper(args, inf_dir: Path, cfg: dict[str, Any], utils: Any) -> dict[str, Any]:
  
    # ---- resize patch height based on cell area ----
    resize_output = utils.resize_patch_height_by_cell(
        train_dir=inf_dir,
        original_ph=cfg["patch_height"],
        original_cell_area=cfg["med_cell_area"],
        min_ph=cfg["patch_height"],
        max_ph= None,
        comp_area=args.auto_rescale_cell_area,
    )

    if isinstance(resize_output, int):
        adj_ph = resize_output
        adj_comp_area = cfg["med_cell_area"]
        adj_p95 = cfg["ninety_five_perc_area"]

    elif isinstance(resize_output, (tuple, list)):
        if len(resize_output) == 1:
            adj_ph = int(resize_output[0])
            adj_comp_area = cfg["med_cell_area"]
            adj_p95 = cfg["ninety_five_perc_area"]
        elif len(resize_output) == 3:
            adj_ph, adj_comp_area, adj_p95 = resize_output
        else:
            raise ValueError(f"resize_patch_height_by_cell returned {len(resize_output)} items: {resize_output!r}")

    else:
        raise ValueError(f"resize_patch_height_by_cell returned unsupported type: {type(resize_output)} -> {resize_output!r}")

    cfg["adj_patch_height"] = int(adj_ph)
    cfg["adj_med_cell_area"] = float(adj_comp_area)
    cfg["adj_p95_cell_area"] = float(adj_p95)

    # ---- compute adjusted CHT final dim ----
    if args.hspc_nd2_chan is not None:

        cfg["adj_cht_final_dim"] = utils.export_nd2_channel_mips(nd2_dir=inf_dir,
                                                                 out_dir=None,
                                                                 nd2_rgb_index=args.nd2_rgb_index
                                                                 )      
        return cfg

    # gather image 95th percentile dimensions
    widths: list[int] = []
    input_files = sorted(
        p for p in inf_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        and not p.name.lower().endswith(("_mask.png", "_full.png", "_cellseg.png"))
    )

    for p in input_files:
        try:
            with Image.open(p) as im:
                widths.append(max(im.size)) 
        except Exception:
            continue

    if not widths:
        print(f"Could not calculate image dims: using original cht_final_dim={cfg['cht_final_dim']}")
        if isinstance(cfg["cht_final_dim"], dict):
            cfg["adj_cht_final_dim"] = {k: int(v) for k, v in cfg["cht_final_dim"].items()}
        else:
            cfg["adj_cht_final_dim"] = int(cfg["cht_final_dim"])
        return cfg

    max_dim_95 = float(np.percentile(widths, 95))

    ## scale cht_final_dim with patch_height ratio
    scale = float(adj_ph) / float(cfg["patch_height"])
    
    ## supporting either cht_final_dim small, large or one!
    if isinstance(cfg["cht_final_dim"], dict):
        adj = {}
        for k, v in cfg["cht_final_dim"].items():
            poss_adj = int(round(float(v) * scale))
            adj[k] = int(min(poss_adj, max_dim_95))
        cfg["adj_cht_final_dim"] = adj
    else:
        poss_adj = int(round(float(cfg["cht_final_dim"]) * scale))
        cfg["adj_cht_final_dim"] = int(min(poss_adj, max_dim_95))
        
    print(f'Instance Segmentation will use average cell area of {cfg["adj_med_cell_area"]} pix and upper bound {cfg["adj_p95_cell_area"]} pix')
    return cfg

def build_patches_for_splits(
    *,
    args: argparse.Namespace,
    inf_dir: Path,
    cfg: dict[str, Any],
    cht_proc,
):
    """
    After CHT masks exist, create crop_and_rotated + patches for each split (or root).
    Returns roi_df (concat across splits).
    """
    import pandas as pd

    # choose which roots to process
    if cfg.get("split_small_dir") and cfg.get("split_large_dir") and isinstance(cfg.get("adj_cht_final_dim", cfg.get("cht_final_dim")), dict):
        jobs = [
            (cfg["split_small_dir"], cfg["adj_cht_final_dim"]["small"]),
            (cfg["split_large_dir"], cfg["adj_cht_final_dim"]["large"]),
        ]
        if cfg.get("split_between_dir") and cfg.get("between_cht_path") is not None:
            jobs.append((cfg["split_between_dir"], cfg["adj_cht_final_dim"]["large"]))
    else:
        jobs = [("", int(cfg["adj_cht_final_dim"]))]  # only one cht final dimension

    roi_dfs = []
    for split_name, final_dim in jobs:
        root = inf_dir if split_name == "" else (inf_dir / split_name)

        ### run with adjusted patch height + cht final dimensions
        _, _, roi_df = cht_proc.dir_image_proc_cht(
            root_dir=root,
            cht_train_dir=root / "crop_and_rotated",
            patch_dir=root / "patches",
            patch_height=int(cfg["adj_patch_height"]),
            cht_final_dim=int(final_dim),
            print_img=False,
            create_weight_maps=False,
            rotation_marigin=None,
        )
        roi_dfs.append(roi_df)

    return pd.concat(roi_dfs, ignore_index=True) if roi_dfs else None
  
def run_hspc_for_split(
    *,
    split_root: Path,          # e.g., inf_dir/"small"
    split_name: str,           # "small"|"large"|"between" (for debugging/logs)
    cht_final_dim: int,        # dimension to pass to assemble
    inf_dir: Path,
    cfg: dict,
    args: argparse.Namespace,
    unf,
    cht_proc) -> Path:
    """
    Runs HSPC UNet on split_root/patches and assembles probs for split_root/crop_and_rotated.
    Returns path to the produced cellcounts CSV.
    """
    patches_dir = split_root / "patches"
    crop_dir = split_root / "crop_and_rotated"

    if not split_root.is_dir() or not any(split_root.iterdir()):
        raise FileNotFoundError(f"Split dir missing/empty: {split_root}")
    if not patches_dir.is_dir():
        raise FileNotFoundError(f"Missing patches dir for {split_name}: {patches_dir}")
    if not crop_dir.is_dir():
        raise FileNotFoundError(f"Missing crop_and_rotated dir for {split_name}: {crop_dir}")

    ## predict hspc on patches
    unf.run_unet(
        model_path=cfg["hspc_model_path"],
        root_dir=patches_dir,
        output_path=inf_dir,
        aug_type=cfg["hspc_aug_type"],
        rgb_to_grey=cfg["hspc_rgb_to_grey"],
        med_cell_area=cfg["adj_med_cell_area"],
        ninety_five_perc_area=cfg["adj_p95_cell_area"],
        batch_size=args.batch_size,
        fract_cell_threshold=0.7,
        mask_type="hspc",
        implementation=cfg["hspc_model_arch"],
        save_prob_maps=True,
        nd2_chan=args.hspc_nd2_chan,
        nd2_rgb_index=None,
    )
    
    ## stitch + count
    cellcounts_csv = cht_proc.assemble_probs_per_dir(
        image_dir=crop_dir,
        patch_dir=patches_dir,
        cht_final_dim=int(cht_final_dim),
        validation=False,
        cellprob_thresholds=[cfg["hspc_cellprob_threshold"]],
        med_cell_area=cfg["adj_med_cell_area"],
        ninety_five_perc_area=cfg["adj_p95_cell_area"],
        aug_type=cfg["hspc_aug_type"],
        rgb_to_grey=cfg["hspc_rgb_to_grey"]
    )
    
    return Path(cellcounts_csv)

def run_hspc_splits(
    *, args: argparse.Namespace, inf_dir: Path, cfg: dict, unf, cht_proc):
    import pandas as pd
    import shutil

    (inf_dir / "stitched").mkdir(parents=True, exist_ok=True)

    med_cell_area = cfg["med_cell_area"]
    ninety_five_perc_area = cfg["ninety_five_perc_area"]

    #  which splits to run
    split_jobs: list[tuple[str, int]] = []

    # split case: combined OR self_trained with large model (i.e., cfg["large_cht_model_path"] exists)
    if cfg.get("split_small_dir") and cfg.get("split_large_dir") and isinstance(cfg.get("cht_final_dim"), dict):
        split_jobs.append((cfg["split_small_dir"], cfg["adj_cht_final_dim"]["small"]))
        split_jobs.append((cfg["split_large_dir"], cfg["adj_cht_final_dim"]["large"]))
        if cfg.get("split_between_dir") and cfg.get("between_cht_path") is not None:
            # "between" uses large dims -- due to chem_screen context
            split_jobs.append((cfg["split_between_dir"], cfg["adj_cht_final_dim"]["large"]))
    else:
        # non-split case
        split_jobs.append(("", int(cfg["adj_cht_final_dim"])))  # "" means inf_dir itself

    dfs = []
    for split_name, final_dim in split_jobs:
        split_root = inf_dir if split_name == "" else (inf_dir / split_name)

        cellcounts_csv = run_hspc_for_split(
            split_root=split_root,
            split_name=split_name or "root",
            cht_final_dim=final_dim,
            inf_dir=inf_dir,
            cfg=cfg,
            args=args,
            unf=unf,
            cht_proc=cht_proc
        )

        stitched_src = Path(split_root / "stitched")
        stitched_dst = Path(inf_dir) / "stitched"
        if stitched_src.is_dir() and stitched_src.resolve() != stitched_dst.resolve():
            shutil.copytree(stitched_src, stitched_dst, dirs_exist_ok=True)

        dfs.append(pd.read_csv(cellcounts_csv))

    combined_df = pd.concat(dfs, ignore_index=True)
    return combined_df
    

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

    img_dir = Path(args.img_dir).expanduser().resolve()

    ## where images will be moved and then model ran 
    ## do not want to overwrite original images
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)

    ## root directory where models are kept locally in lab
    model_root = Path('/workspace/ai_imaging_models/models')

    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")

    ## PRE-SETS DICTIONARY -- MODEL LOADING / HYPERPERAMs
    cfg = load_cfg_from_img_type(args, model_root=model_root, utils=utils)
    
    ## function to select images based on chosen functions
    tf_dict, parse_var_df, tf_df, config_df = resolve_image_selection(
        args, img_dir, inf_dir, utils, int_cli, gen_config)
    
    if args.auto_rescale_cell_area is not None:
        cfg = preproc_hspc_wrapper(args, inf_dir, cfg, utils)
    else:
        # still set defaults for downstream (optional but convenient)
        cfg["adj_patch_height"] = cfg["patch_height"]
        cfg["adj_med_cell_area"] = cfg["med_cell_area"]
        cfg["adj_p95_cell_area"] = cfg["ninety_five_perc_area"]
        cfg["adj_cht_final_dim"] = cfg["cht_final_dim"]

    if cfg["adj_patch_height"] != cfg["patch_height"]:
        cfg["hspc_post_proc_rescale"] = cfg["adj_patch_height"]
    else:
        cfg["hspc_post_proc_rescale"] = None

    ## run CHT segmentation
    run_cht_inference_cfg(args = args, inf_dir = inf_dir, cfg= cfg, unf=unf)

    if args.mode == "full":

        roi_df = build_patches_for_splits(args=args, inf_dir=inf_dir, cfg=cfg, cht_proc=cht_proc)
    
        ## run HSPC on multiple splits
        combined_df = run_hspc_splits(args=args, inf_dir=inf_dir, cfg=cfg, unf=unf, cht_proc=cht_proc)
    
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

        # calculate inter-human agreeement if specified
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
                med_cell_area = cfg["adj_med_cell_area"], 
                ninety_five_perc_area = cfg["adj_p95_cell_area"],
                rgb_to_grey = cfg["hspc_rgb_to_grey"],
                aug_type = cfg["hspc_aug_type"],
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
