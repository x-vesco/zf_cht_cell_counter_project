import argparse
from pathlib import Path
import sys
import os
import json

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
    parser.add_argument('--name_of_annotator', metavar='who_counted_cells', type=str, default="Unknown",
                        help='Name of annotator of cell-counter that created .rois')                                
    parser.add_argument('--json_path', metavar='metavar_json_path', type=str, default=Path.cwd(),
                        help='''If --img_type == "self_trained" need to provide full path to train_zebrafish_counter_mm_dd_yyyy.json 
                                      note: please make sure .json and model paths (_ckpt.pth) in this file are current if have been moved''')
    parser.add_argument('--batch_size', metavar='batch_size', type=int, default=1,
                        help='Batch size used for predictions - Larger batch sizes increase speed but need greater GPU availability')
    parser.add_argument('--cht_nd2_chan', metavar='cht_nd2', type=int, default=None,
                        help='Channel dimension (as.int) for .nd2 files for CHT tissue reporting transgene')
    parser.add_argument('--hspc_nd2_chan', metavar='hspc_nd2', type=int, default=None,
                        help='Channel dimension (as.int) for .nd2 files for HPSC cell reporting transgene')
    parser.add_argument('--cht_nd2_chan_color', metavar='cht_col', type=str, default=None,
                        help='"red", "green", "blue":  color to save and train w/ RGB images for CHT tissue reporting transgene')
    parser.add_argument('--hspc_nd2_chan_color', metavar='hspc_col', type=str, default=None,
                        help='"red", "green", "blue":  color to save and train w/ RGB images for HPSC cell reporting transgene')

    return parser

  ## the actual complied commands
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
    from . import generate_config as config

    img_dir = Path(args.img_dir).expanduser().resolve()

    ## nd2-specific channels
    cht_nd2_chan = args.cht_nd2_chan
    hspc_nd2_chan = args.hspc_nd2_chan
    cht_nd2_chan_color = args.cht_nd2_chan_color
    hspc_nd2_chan_color = args.hspc_nd2_chan_color

    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
    model_root = Path('/workspace/ai_imaging_models/models')

    ## defaults 
    large_cht_model_name = None
    between_cht_name = None 
    large_cht_model_arch = None
    split_small_dir = None
    split_large_dir = None
    cutoff = None
    small_cellprob_threshold = None
    large_cellprob_threshold = None
    between_cht_rgb_to_grey = None
    between_cht_aug_type = None
    split_between_dir = None
    between_model_arch = None
    between_cellprob_threshold = None

    if args.img_type == "keyence":
        cht_model_name = "keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth"
        hspc_model_name = "stdgreyconv_original_08_06_2025_keyence_training_imgs_weight_hspc_ckpt.pth"
        cht_model_arch = "Unet"
        hspc_model_arch = "Unet"
        cht_aug_type = "original"
        cht_rgb_to_grey = "stdgreyconv"   
        hspc_aug_type = "original"
        hspc_rgb_to_grey = "stdgreyconv"        
        patch_height = 96
        cht_final_dim = 640
        med_cell_area = 9.239933101762512
        ninety_five_perc_area = 14.0
        small_cellprob_threshold = 0.60
    elif args.img_type == "chem_screen":
        cht_model_name = "stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth"
        large_cht_model_name = "stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth"
        hspc_model_name = "stdgreyconv_original_08_05_2025_chem_screen_weight_ckpt.pth"
        cht_model_arch = "Unet"
        large_cht_model_arch = "Unet"
        hspc_model_arch = "Unet"
        cht_aug_type = "original"
        cht_rgb_to_grey = "stdgreyconv"   
        hspc_aug_type = "original"
        hspc_rgb_to_grey = "stdgreyconv"        
        patch_height = 128
        cht_final_dim = 1286
        med_cell_area = 10.580242861831309
        ninety_five_perc_area = 18.0
        cutoff = 2048
        small_cellprob_threshold = 0.85
        large_cellprob_threshold = 0.80
        split_small_dir = None 
        split_large_dir = None
    elif args.img_type == "combined":
        cht_model_name = "keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth"
        between_cht_name = "stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth"
        large_cht_model_name = "stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth"
        hspc_model_name = "stdgreyconv_original_08_13_2025_comb_cs_stch_weight_hspc_ckpt.pth"
        cht_model_arch = "Unet"
        between_model_arch = "Unet"
        large_cht_model_arch = "Unet" 
        hspc_model_arch = "Unet"
        cht_aug_type = "original"
        cht_rgb_to_grey = "stdgreyconv"
        between_cht_rgb_to_grey = "stdgreyconv"
        hspc_rgb_to_grey = "stdgreyconv"   
        hspc_aug_type = "original"
        between_cht_aug_type = "original"
        patch_height = 128
        cht_final_dim = {
        "small": 640,    # for images <= cutoff
        "large": 1286    # for images > cutoff
        }
        med_cell_area = 9.910088
        ninety_five_perc_area = 16.0
        cutoff = (640, 2048)
        small_cellprob_threshold = 0.60
        between_cellprob_threshold = 0.85
        large_cellprob_threshold = 0.80
        split_small_dir = "small"
        split_large_dir = "large"
        split_between_dir = "between"
        
    elif args.img_type == "self_trained":
    
        if not getattr(args, "json_path", None):
            raise ValueError("--json_path is required when --img_type=self_trained")
    
        file_path = Path(args.json_path).expanduser().resolve()
    
        if file_path.suffix.lower() != ".json":
            raise ValueError(f"--json_path must point to a .json file, got: {file_path}")
    
        try:
            with file_path.open("r", encoding="utf-8") as f:
                meta_dict = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"JSON not found: {file_path}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON at {file_path}: {e}")
      
        if meta_dict['cht_model_large']['used']:
            large_cht_model_path = Path(meta_dict['cht_model_large']['checkpoint_path'])
            large_cht_model_arch = meta_dict['cht_model_large']['architecture']
            large_cellprob_threshold = meta_dict['cht_model_large']['cellprob_threshold']
            split_small_dir = "small"
            split_large_dir = "large"
            cht_final_dim = {
                          "small": meta_dict['cht_final_dim'],    
                          "large": meta_dict['cht_final_dim']  
                          }
        else:
            cht_final_dim = meta_dict['cht_final_dim']
        cht_model_path = Path(meta_dict['cht_model']['checkpoint_path'])
        hspc_model_path = Path(meta_dict['hspc_model']['checkpoint_path'])
        small_cellprob_threshold = meta_dict['cht_model']['cellprob_threshold']
        cht_model_arch = meta_dict['cht_model']['architecture']
        large_cht_model_arch = meta_dict['hspc_model']['architecture']
        hspc_model_arch = meta_dict['hspc_model']['architecture']
        cht_aug_type = meta_dict['cht_model']['aug_type']
        hspc_aug_type = meta_dict['hspc_model']['aug_type']
        cht_rgb_to_grey = meta_dict['cht_model']['rgb_to_grey']
        hspc_rgb_to_grey = meta_dict['hspc_model']['rgb_to_grey']
        patch_height = meta_dict['patch_height']
        med_cell_area = meta_dict['med_cell_area']
        ninety_five_perc_area = meta_dict['ninety_five_perc_area']
        cutoff = meta_dict['cutoff']
    else:
        raise ValueError(f"Arguement --img_type is needed: currently {args.img_type}")
    
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)

    ## specific to nd2 images
    if cht_nd2_chan is not None or hspc_nd2_chan is not None:
        med_cell_area = 30
        ninety_five_perc_area = 55
        small_cellprob_threshold = 0.10
    
    ## loading in correct directories from hugging face
    if args.img_type != "self_trained":
        hf_id = "x-vesco"  ## my hugging_face id 
        hf_repo = "zf_cell_counter" ## the repos name 

        cht_model_path = utils.get_model_path(cht_model_name, model_root, hf_id, hf_repo)
        between_cht_path = utils.get_model_path(between_cht_name, model_root, hf_id, hf_repo)
        large_cht_model_path = utils.get_model_path(large_cht_model_name, model_root, hf_id, hf_repo)
        hspc_model_path = utils.get_model_path(hspc_model_name, model_root, hf_id, hf_repo)

    if args.specify_images == "interactive":
        config, parse_var_df = int_cli.interactive_file_variable_chooser(img_dir)
        tf_dict = config["files"]
    if args.specify_images == "config":
        ## creating dictionary to store these variables as .jsons
        config = {}
        tf_df = pd.read_csv(img_dir / "zf_counter_config.csv")
        tf_dict = dict(zip(tf_df["file"], tf_df["useable"]))
        config["files"] = tf_dict
    else:
        tf_dict = None
    
    if str(img_dir).endswith("csv") or str(img_dir).endswith(".xlsx"):
        config_df = config.read_image_index(index_path = str(img_dir), 
                                            path_col_name = "path", 
                                            target_dir = inf_dir)
        utils.copy_new_dir_filewise(tf_df = config_df,
                                    new_dir = inf_dir, 
                                    src_col="file_full", 
                                    flag_col="useable")
        config_df.to_csv(Path(inf_dir) / "config_matrix.csv")                          
    else:             
        if not img_dir.exists() or not img_dir.is_dir():
            raise FileNotFoundError(f"The provided path '{img_dir}' is not a valid directory.")
        ## copying images to new directory for inference
        utils.copy_new_dir(img_dir, inf_dir, needed_exts = None, tf_dict = tf_dict)
    
    if args.img_type in ["chem_screen", "combined"]:
        unf.run_split_cht_unet(root_dir = inf_dir, 
                              small_model_path = cht_model_path,
                              large_model_path = large_cht_model_path,
                              cutoff = cutoff,
                              small_model_rgb_to_grey = cht_rgb_to_grey,
                              large_model_rgb_to_grey = cht_rgb_to_grey,
                              small_model_aug_type = cht_aug_type,
                              large_model_aug_type = cht_aug_type,
                              batch_size = args.batch_size,
                              small_implementation = cht_model_arch, 
                              large_implementation = large_cht_model_arch,
                              small_cellprob_threshold = small_cellprob_threshold,
                              large_cellprob_threshold = large_cellprob_threshold,
                              split_small_dir = split_small_dir,
                              split_large_dir = split_large_dir,
                              between_model_path = between_cht_path, 
                              between_model_rgb_to_grey = between_cht_rgb_to_grey,
                              between_model_aug_type = between_cht_aug_type,
                              split_between_dir = split_between_dir,
                              between_implementation = between_model_arch,
                              between_cellprob_threshold = between_cellprob_threshold)
    else:    
        unf.run_unet(model_path = cht_model_path,
                    root_dir = inf_dir,
                    output_path = inf_dir,
                    aug_type = cht_aug_type,
                    rgb_to_grey= cht_rgb_to_grey,
                    batch_size = args.batch_size,
                    fract_cell_threshold = 0.7,
                    mask_type = "tail",
                    implementation = cht_model_arch,
                    save_prob_maps = False, 
                    cellprob_threshold = small_cellprob_threshold,
                    post_proc_rescale = int(640), 
                    nd2_chan = cht_nd2_chan,
                    nd2_chan_color = cht_nd2_chan_color)
        
        if cht_nd2_chan is not None and hspc_nd2_chan is not None:
            cht_final_dim = utils.export_nd2_channel_mips(nd2_dir = inf_dir,
                                                          channel = hspc_nd2_chan,
                                                          out_dir = None,
                                                          normalize = True,
                                                          verbose = True,
                                                          save_color_img = True,
                                                          channel_color= hspc_nd2_chan_color)
              
    if args.mode == "full":
        if args.img_type == "combined":
            inter_roi_dfs = []
            if (Path(inf_dir) / split_small_dir).is_dir() and any((Path(inf_dir) / split_small_dir).iterdir()):
                _, _, small_roi_df = cht_proc.dir_image_proc_cht(root_dir=inf_dir / split_small_dir,
                                                          cht_train_dir=Path(inf_dir) / split_small_dir / "crop_and_rotated",
                                                          patch_dir=Path(inf_dir) / split_small_dir / "patches",
                                                          patch_height=patch_height,
                                                          cht_final_dim=cht_final_dim["small"],
                                                          print_img=False,
                                                          create_weight_maps=True,
                                                          rotation_marigin=None)
                inter_roi_dfs.append(small_roi_df)                                            
            if (Path(inf_dir) / split_large_dir).is_dir() and any((Path(inf_dir) / split_large_dir).iterdir()):
                _, _, large_roi_df = cht_proc.dir_image_proc_cht(root_dir=inf_dir / split_large_dir,
                                                          cht_train_dir=Path(inf_dir) / split_large_dir / "crop_and_rotated",
                                                          patch_dir=Path(inf_dir) / split_large_dir / "patches",
                                                          patch_height=patch_height,
                                                          cht_final_dim=cht_final_dim["large"],
                                                          print_img=False,
                                                          create_weight_maps=True,
                                                          rotation_marigin=None)  
                inter_roi_dfs.append(large_roi_df)                                            
            if (Path(inf_dir) / split_between_dir).is_dir() and any((Path(inf_dir) / split_between_dir).iterdir()):
                _, _, btw_roi_df = cht_proc.dir_image_proc_cht(root_dir=inf_dir / split_between_dir,
                                                            cht_train_dir=Path(inf_dir) / split_between_dir / "crop_and_rotated",
                                                            patch_dir=Path(inf_dir) / split_between_dir / "patches",
                                                            patch_height=patch_height,
                                                            cht_final_dim=cht_final_dim["large"],
                                                            print_img=False,
                                                            create_weight_maps=True,
                                                            rotation_marigin=None) 
                inter_roi_dfs.append(btw_roi_df)
            roi_df = pd.concat(inter_roi_dfs, ignore_index=True)
        else:  
            _, _, roi_df = cht_proc.dir_image_proc_cht(root_dir=inf_dir,
                                                      cht_train_dir=Path(inf_dir) / "crop_and_rotated",
                                                      patch_dir=Path(inf_dir) / "patches",
                                                      patch_height=patch_height,
                                                      cht_final_dim=cht_final_dim,
                                                      print_img=False,
                                                      create_weight_maps=True,
                                                      rotation_marigin=None)      
        if args.img_type == "combined":
            (inf_dir / "stitched").mkdir(parents=True, exist_ok=True)
            import pandas as pd
            dfs = []
             ## creates _probs.npy
            if (Path(inf_dir) / split_small_dir).is_dir() and any((Path(inf_dir) / split_small_dir).iterdir()):

                unf.run_unet(model_path = hspc_model_path,
                             root_dir = Path(inf_dir) / split_small_dir / "patches",
                             output_path = inf_dir,
                             aug_type = hspc_aug_type,
                             rgb_to_grey=hspc_rgb_to_grey,
                             batch_size = args.batch_size,
                             fract_cell_threshold = 0.7,
                             mask_type = "hspc",
                             implementation = hspc_model_arch,
                             save_prob_maps = True)      
                cht_proc.assemble_probs_per_dir(Path(inf_dir) / split_small_dir / "crop_and_rotated", 
                                  patch_dir = Path(inf_dir) / split_small_dir / "patches",
                                  cht_final_dim = cht_final_dim["small"],
                                  validation = False,
                                  cellprob_thresholds = [0.5],
                                  med_cell_area = med_cell_area,
                                  ninety_five_perc_area = ninety_five_perc_area)
                shutil.copytree(Path(inf_dir) / split_small_dir / "stitched", (inf_dir / "stitched"), dirs_exist_ok=True)
                for f in os.listdir(Path(inf_dir) / split_small_dir):
                    if f.lower().endswith(".csv") and "cellcounts" in f.lower():
                        small_csv = os.path.join(inf_dir, split_small_dir, f)
                        break
                small_df = pd.read_csv(small_csv)
                dfs.append(small_df)                 
            if (Path(inf_dir) / split_large_dir).is_dir() and any((Path(inf_dir) / split_large_dir).iterdir()):

                unf.run_unet(model_path = hspc_model_path,
                             root_dir = Path(inf_dir) / split_large_dir / "patches",
                             output_path = inf_dir,
                             aug_type = hspc_aug_type,
                             rgb_to_grey=hspc_rgb_to_grey,
                             batch_size = args.batch_size,
                             fract_cell_threshold = 0.7,
                             mask_type = "hspc",
                             implementation = hspc_model_arch,
                             save_prob_maps = True)                                 
                cht_proc.assemble_probs_per_dir(Path(inf_dir) / split_large_dir / "crop_and_rotated", 
                                                patch_dir = Path(inf_dir) / split_large_dir / "patches",
                                                cht_final_dim = cht_final_dim["large"],
                                                validation = False,
                                                cellprob_thresholds = [0.5],
                                                med_cell_area = med_cell_area,
                                                ninety_five_perc_area = ninety_five_perc_area)
                shutil.copytree(Path(inf_dir) / split_large_dir / "stitched", (inf_dir / "stitched"), dirs_exist_ok=True)
                for f in os.listdir(Path(inf_dir) / split_large_dir):
                    if f.lower().endswith(".csv") and "cellcounts" in f.lower():
                        large_csv = os.path.join(inf_dir, split_large_dir, f)
                        break
                large_df = pd.read_csv(large_csv)
                dfs.append(large_df)
            if (Path(inf_dir) / split_between_dir).is_dir() and any((Path(inf_dir) / split_between_dir).iterdir()):

                unf.run_unet(model_path = hspc_model_path,
                             root_dir = Path(inf_dir) / split_between_dir / "patches",
                             output_path = inf_dir,
                             aug_type = hspc_aug_type,
                             rgb_to_grey=hspc_rgb_to_grey,
                             batch_size = args.batch_size,
                             fract_cell_threshold = 0.7,
                             mask_type = "hspc",
                             implementation = hspc_model_arch,
                             save_prob_maps = True)                                 
                cht_proc.assemble_probs_per_dir(Path(inf_dir) / split_between_dir / "crop_and_rotated", 
                                                patch_dir = Path(inf_dir) / split_between_dir / "patches",
                                                cht_final_dim = cht_final_dim["large"],
                                                validation = False,
                                                cellprob_thresholds = [0.5],
                                                med_cell_area = med_cell_area,
                                                ninety_five_perc_area = ninety_five_perc_area)
                shutil.copytree(Path(inf_dir) / split_between_dir / "stitched", (inf_dir / "stitched"), dirs_exist_ok=True)
                for f in os.listdir(Path(inf_dir) / split_between_dir):
                    if f.lower().endswith(".csv") and "cellcounts" in f.lower():
                        between_csv = os.path.join(inf_dir, split_between_dir, f)
                        break
                between_df = pd.read_csv(between_csv)
                dfs.append(between_df)                
            combined_df = pd.concat(dfs, ignore_index=True)
            combined_df.to_csv(Path(inf_dir) / f"{inf_dir.name}_cellcounts_{date_mm_dd_yyyy}.csv", index=False)
        else:
            ## creates _probs.npy 
            unf.run_unet(model_path = hspc_model_path,
                         root_dir = Path(inf_dir) / "patches",
                         output_path = inf_dir,
                         aug_type = hspc_aug_type,
                         rgb_to_grey=hspc_rgb_to_grey,
                         batch_size = args.batch_size,
                         fract_cell_threshold = 0.7,
                         mask_type = "hspc",
                         implementation = hspc_model_arch,
                         save_prob_maps = True
                         )
                          
            full_cellcounts_csv = cht_proc.assemble_probs_per_dir(image_dir = Path(inf_dir) / "crop_and_rotated", 
                                                                  patch_dir = Path(inf_dir) / "patches",
                                                                  cht_final_dim = cht_final_dim,
                                                                  validation = False,
                                                                  cellprob_thresholds = [0.5],
                                                                  med_cell_area = med_cell_area,
                                                                  ninety_five_perc_area = ninety_five_perc_area)
            combined_df = pd.read_csv(full_cellcounts_csv)
        if args.specify_images == "interactive" and parse_var_df.shape[1] > 2:
            combined_df['stem'] = combined_df['file'].apply(
                lambda p: Path(p).stem if pd.notna(p) else pd.NA)
            parse_var_df['stem'] = parse_var_df['file'].apply(
                lambda p: Path(p).stem if pd.notna(p) else pd.NA)
            combined_df = pd.merge(combined_df, parse_var_df, how='left', on='stem')
            combined_df.to_csv(Path(inf_dir) / f"{inf_dir.name}_cellcounts_{date_mm_dd_yyyy}.csv", index=False)
        elif args.specify_images == "config" and len(tf_df.columns) > 2:
            combined_df['stem'] = combined_df['file'].apply(
                lambda p: Path(p).stem if pd.notna(p) else pd.NA)
            tf_df['stem'] = tf_df['file'].apply(
                lambda p: Path(p).stem if pd.notna(p) else pd.NA)
            combined_df = pd.merge(combined_df, td_df, how='left', on='stem')
            combined_df.to_csv(Path(inf_dir) / f"{inf_dir.name}_cellcounts_{date_mm_dd_yyyy}.csv", index=False)
            ## right now just supporting the first column that is not run or file
            for col in tf_df.columns:
                if col in ["run", "file", "stem"]:
                    continue
                else:
                    config["exp_var"] = col
                    config["multi_var_handling"] = "single"
                    break
        elif str(img_dir).endswith("csv") or str(img_dir).endswith(".xlsx"):
            combined_df['stem'] = combined_df['file'].apply(
                lambda p: Path(p).stem if pd.notna(p) else pd.NA).astype('string')
            config_df['stem'] = config_df['file'].apply(
                lambda p: Path(p).stem if pd.notna(p) else pd.NA).astype('string')
            config_df = config_df.rename(columns={'file': 'original_file'}) 
            combined_df = pd.merge(combined_df, config_df, how='left', on='stem')
            combined_df = combined_df.drop_duplicates()
            combined_df.to_csv(Path(inf_dir) / f"{inf_dir.name}_cellcounts_{date_mm_dd_yyyy}.csv", index=False)
            
            
        ## optional run of comparing inter-human agreement if have ImageJ annotated .roi files
        if args.roi_dir is not None:
            print("Running Interhuman Agreement Comparision")
            roi_dir = Path(args.roi_dir).expanduser().resolve()
            assert roi_dir.exists(), f".roi dir provided but directory path not found: {roi_dir}"
            human_agree_df = utils.compute_annot_agreement_hungarian(roi_dir = str(roi_dir), 
                                  root_dir = str(inf_dir / "stitched"), 
                                  simp_npy = False, 
                                  name_of_annotator = args.name_of_annotator,
                                  print_overlap_img = True, 
                                  min_pos_dis = 3,
                                  cht_rot_df = roi_df,
                                  ground_truth = "roi_dir",
                                  save_dir = "root_dir")

    return 0 ## ensures ran               
          
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

### supports both main function and and python - .py running 
if __name__ == "__main__":
    raise SystemExit(main())
