import argparse
from pathlib import Path
import shutil

parser = argparse.ArgumentParser(description='Run a pre-trained model to quantify the number of HSPCs in a given CHT image')
parser.add_argument('--img_dir', metavar='image_directory', type=str, default=Path.cwd(),
                    help='Image directory: All images in this directory will be evaluated')
parser.add_argument('--img_type', metavar='image_type', type=str, default="keyence",  # nargs='+',
                    help="""Currently supported trained models by training images:
                            "keyence": Runx-mCherry images (640x480) from Blaser lab microscope
                              - denser HSPCs in CHT region / consistent orientation
                            "chem_screen": Runx-mCherry 1806 × 1753 pixels (+-449 × 454) images from chemical screening laboratory
                              - much more spaced out with large areas of black space
                            "combined": trained on both of these directories
                              - best to use if unsure on fit but is less effective at predicting CHT region""")
parser.add_argument('--mode', metavar='mode', type=str, default="full",
                    help="""Running mode. Valid values:
                            - tail: outputs just predicted CHT (img_mask.png) for each region                             
                            - full: outputs predicted CHT, and directory with HSPCs imgs, and csv of HSPC counts
                            """)                                  
parser.add_argument('--inf_dir', metavar='inference_directory', type=str, default=(Path.cwd() / "inference"),
                    help='''Inference directory: All images will be coppied to here, with CHT and HSPC infernence
                          -cell-counts will be found at this directory''')
parser.add_argument('--batch_size', metavar='batch_size', type=int, default=16,
                    help='Batch size used for predictions - Larger batch sizes increase speed but need greater GPU availability')

args = parser.parse_args()

img_dir = Path(args.img_dir).expanduser().resolve()

if not img_dir.exists() or not img_dir.is_dir():
    raise FileNotFoundError(f"The provided path '{img_dir}' is not a valid directory.")

if __name__ == "__main__":
    import numpy as np
    import copy 
    import sys 
    import shutil

    ## loading in all functions to complete pipeline
    import a03_cht_patch_proc as cht_proc
    import a06_deployed_loops as unf
    import a04_utils as utils
    
    model_root = '/workspace/ai_imaging_models/models'

    if args.img_type == "keyence":
        cht_model_path = "keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth"
        hspc_model_path = "stdgreyconv_original_08_06_2025_keyence_training_imgs_weight_hspc_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"   
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"        
        args.patch_height = 96
        args.cht_final_dim = 640
        args.med_cell_area = 9.239933101762512
        args.ninety_five_perc_area = 14.0
    elif args.img_type == "chem_screen":
        cht_model_path = "stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth"
        large_cht_model_path = "stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth"
        hspc_model_path = "stdgreyconv_original_08_05_2025_chem_screen_weight_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"   
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"        
        args.patch_height = 128
        args.cht_final_dim = 1286
        args.med_cell_area = 10.580242861831309
        args.ninety_five_perc_area = 18.0
        args.cutoff = 2048
        args.small_cellprob_threshold = 0.85
        args.large_cellprob_threshold = 0.80
        args.split_small_dir = None 
        args.split_large_dir = None
        args.between_model_path = None
        args.between_model_rgb_to_grey = None
        args.between_model_aug_type = None
        args.split_between_dir = None
        args.between_implementation = None
        args.between_cellprob_threshold = None        
    elif args.img_type == "combined":
        cht_model_path = "keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth"
        large_cht_model_path = "stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth"
        hspc_model_path = "stdgreyconv_original_08_13_2025_comb_cs_stch_weight_hspc_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"
        args.hspc_rgb_to_grey = "stdgreyconv"   
        args.hspc_aug_type = "original"
        args.patch_height = 128 ## patch height in combined model! 
        args.cht_final_dim = {
        "small": 640,    # for images <= cutoff
        "large": 1286    # for images > cutoff
        }
        args.med_cell_area = 9.910088
        args.ninety_five_perc_area = 16.0
        args.cutoff = (640, 2048)
        args.small_cellprob_threshold = 0.50
        args.large_cellprob_threshold = 0.80
        args.split_small_dir = "small"
        args.split_large_dir = "large"
        args.between_model_path = "stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth"
        args.between_model_rgb_to_grey = "stdgreyconv"
        args.between_model_aug_type = "original"
        args.split_between_dir = "between"
        args.between_implementation = "between"  
        args.between_cellprob_threshold = 0.85        
    else:
        raise ValueError(f"Arguement --img_type is needed: currently {args.img_type}")
    
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)
    
    utils.copy_new_dir(img_dir, inf_dir)
    
    if args.img_type in ["chem_screen", "combined"]:
        unf.run_split_cht_unet(root_dir = inf_dir, 
                              small_model_path = Path(model_root) / cht_model_path,
                              large_model_path = Path(model_root) / large_cht_model_path,
                              cutoff = args.cutoff,
                              small_model_rgb_to_grey = args.cht_rgb_to_grey,
                              large_model_rgb_to_grey = args.cht_rgb_to_grey,
                              small_model_aug_type = args.cht_aug_type,
                              large_model_aug_type = args.cht_aug_type,
                              batch_size = 16,
                              small_implementation = "Unet", 
                              large_implementation = "Unet",
                              small_cellprob_threshold = args.small_cellprob_threshold,
                              large_cellprob_threshold = args.large_cellprob_threshold,
                              split_small_dir = args.split_small_dir,
                              split_large_dir = args.split_large_dir,
                              between_model_path = Path(model_root) / args.between_model_path,
                              between_model_rgb_to_grey = args.between_model_rgb_to_grey,
                              between_model_aug_type = args.between_model_aug_type,
                              split_between_dir = args.split_between_dir,
                              between_implementation = args.between_implementation,
                              between_cellprob_threshold = args.between_cellprob_threshold)
    else:    
        unf.run_unet(model_path = Path(model_root) / cht_model_path,
                    root_dir = inf_dir,
                    output_path = inf_dir,
                    aug_type = args.cht_aug_type,
                    rgb_to_grey= args.cht_rgb_to_grey,
                    batch_size = args.batch_size,
                    fract_cell_threshold = 0.7,
                    mask_type = "tail",
                    implementation = "Unet",
                    save_prob_maps = False, 
                    cellprob_threshold = 0.6)
              
    if args.mode == "full":
        if args.img_type == "combined":
            if (Path(inf_dir) / args.split_small_dir).is_dir() and any((Path(inf_dir) / args.split_small_dir).iterdir()):
                cht_proc.dir_image_proc_cht(root_dir=inf_dir / args.split_small_dir,
                                            cht_train_dir=Path(inf_dir) / args.split_small_dir / "crop_and_rotated",
                                            patch_dir=Path(inf_dir) / args.split_small_dir / "patches",
                                            patch_height=args.patch_height,
                                            cht_final_dim=args.cht_final_dim["small"],
                                            print_img=False,
                                            create_weight_maps=True,
                                            rotation_marigin=None)
            if (Path(inf_dir) / args.split_large_dir).is_dir() and any((Path(inf_dir) / args.split_large_dir).iterdir()):
                cht_proc.dir_image_proc_cht(root_dir=inf_dir / args.split_large_dir,
                                            cht_train_dir=Path(inf_dir) / args.split_large_dir / "crop_and_rotated",
                                            patch_dir=Path(inf_dir) / args.split_large_dir / "patches",
                                            patch_height=args.patch_height,
                                            cht_final_dim=args.cht_final_dim["large"],
                                            print_img=False,
                                            create_weight_maps=True,
                                            rotation_marigin=None)
            ## running on  chem screen images below 2048 max dimension  for combined directory                               
            if (Path(inf_dir) / args.split_between_dir).is_dir() and any((Path(inf_dir) / args.split_between_dir).iterdir()):
                cht_proc.dir_image_proc_cht(root_dir=inf_dir / args.split_between_dir,
                                            cht_train_dir=Path(inf_dir) / args.split_between_dir / "crop_and_rotated",
                                            patch_dir=Path(inf_dir) / args.split_between_dir / "patches",
                                            patch_height=args.patch_height,
                                            cht_final_dim=args.cht_final_dim["large"],
                                            print_img=False,
                                            create_weight_maps=True,
                                            rotation_marigin=None)                
        else:  
            cht_proc.dir_image_proc_cht(root_dir=inf_dir,
                                        cht_train_dir=Path(inf_dir) / "crop_and_rotated",
                                        patch_dir=Path(inf_dir) / "patches",
                                        patch_height=args.patch_height,
                                        cht_final_dim=args.cht_final_dim,
                                        print_img=False,
                                        create_weight_maps=True,
                                        rotation_marigin=None)      
        if args.img_type == "combined":
            (inf_dir / "stitched").mkdir(parents=True, exist_ok=True)
            import pandas as pd
            from datetime import datetime
            date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
            dfs = []
             ## creates _probs.npy
            if (Path(inf_dir) / args.split_small_dir).is_dir() and any((Path(inf_dir) / args.split_small_dir).iterdir()):
                unf.run_unet(model_path = Path(model_root) / hspc_model_path,
                             root_dir = Path(inf_dir) / args.split_small_dir / "patches",
                             output_path = inf_dir,
                             aug_type = args.hspc_aug_type,
                             rgb_to_grey=args.hspc_rgb_to_grey,
                             batch_size = args.batch_size,
                             fract_cell_threshold = 0.7,
                             mask_type = "hspc",
                             implementation = "Unet",
                             save_prob_maps = True)      
                cht_proc.assemble_probs_per_dir(Path(inf_dir) / args.split_small_dir / "crop_and_rotated", 
                                  patch_dir = Path(inf_dir) / args.split_small_dir / "patches",
                                  cht_final_dim = args.cht_final_dim["small"],
                                  validation = False,
                                  cellprob_thresholds = [0.5],
                                  med_cell_area = args.med_cell_area,
                                  ninety_five_perc_area = args.ninety_five_perc_area)
                shutil.copytree(Path(inf_dir) / args.split_small_dir / "stitched", (inf_dir / "stitched"), dirs_exist_ok=True)
                import os
                for f in os.listdir(Path(inf_dir) / args.split_small_dir):
                    if f.lower().endswith(".csv") and "cellcounts" in f.lower():
                        small_csv = Path(inf_dir) / args.split_small_dir / f
                        break
                smalldf = pd.read_csv(small_csv)
                dfs.append(smalldf)                 
             ## creates _probs.npy 
            if (Path(inf_dir) / args.split_large_dir).is_dir() and any((Path(inf_dir) / args.split_large_dir).iterdir()):
                unf.run_unet(model_path = Path(model_root) / hspc_model_path,
                             root_dir = Path(inf_dir) / args.split_large_dir / "patches",
                             output_path = inf_dir,
                             aug_type = args.hspc_aug_type,
                             rgb_to_grey=args.hspc_rgb_to_grey,
                             batch_size = args.batch_size,
                             fract_cell_threshold = 0.7,
                             mask_type = "hspc",
                             implementation = "Unet",
                             save_prob_maps = True)                                 
                cht_proc.assemble_probs_per_dir(Path(inf_dir) / args.split_large_dir / "crop_and_rotated", 
                                                patch_dir = Path(inf_dir) / args.split_large_dir / "patches",
                                                cht_final_dim = args.cht_final_dim["large"],
                                                validation = False,
                                                cellprob_thresholds = [0.5],
                                                med_cell_area = args.med_cell_area,
                                                ninety_five_perc_area = args.ninety_five_perc_area)
                shutil.copytree(Path(inf_dir) / args.split_large_dir / "stitched", (inf_dir / "stitched"), dirs_exist_ok=True)
                import os
                for f in os.listdir(Path(inf_dir) / args.split_large_dir):
                    if f.lower().endswith(".csv") and "cellcounts" in f.lower():
                        large_csv = Path(inf_dir) / args.split_large_dir / f
                        break
                largedf = pd.read_csv(large_csv)
            if (Path(inf_dir) / args.split_between_dir).is_dir() and any((Path(inf_dir) / args.split_between_dir).iterdir()):
                unf.run_unet(model_path = Path(model_root) / hspc_model_path,
                             root_dir = Path(inf_dir) / args.split_between_dir / "patches",
                             output_path = inf_dir,
                             aug_type = args.hspc_aug_type,
                             rgb_to_grey=args.hspc_rgb_to_grey,
                             batch_size = args.batch_size,
                             fract_cell_threshold = 0.7,
                             mask_type = "hspc",
                             implementation = "Unet",
                             save_prob_maps = True)                                 
                cht_proc.assemble_probs_per_dir(Path(inf_dir) / args.split_between_dir / "crop_and_rotated", 
                                                patch_dir = Path(inf_dir) / args.split_between_dir / "patches",
                                                cht_final_dim = args.cht_final_dim["large"],
                                                validation = False,
                                                cellprob_thresholds = [0.5],
                                                med_cell_area = args.med_cell_area,
                                                ninety_five_perc_area = args.ninety_five_perc_area)
                shutil.copytree(Path(inf_dir) / args.split_between_dir / "stitched", (inf_dir / "stitched"), dirs_exist_ok=True)
                import os
                for f in os.listdir(Path(inf_dir) / args.split_between_dir):
                    if f.lower().endswith(".csv") and "cellcounts" in f.lower():
                        between_csv = Path(inf_dir) / args.split_between_dir / f
                        break
                btwdf = pd.read_csv(between_csv)
                dfs.append(btwdf)
            combined_df = pd.concat(dfs, ignore_index=True)
            combined_df.to_csv(Path(inf_dir) / f"{Path(inf_dir).name}_cellcounts_{date_mm_dd_yyyy}.csv", index=False)
        else:
            ## creates _probs.npy 
            unf.run_unet(model_path = Path(model_root) / hspc_model_path,
                         root_dir = Path(inf_dir) / "patches",
                         output_path = inf_dir,
                         aug_type = args.hspc_aug_type,
                         rgb_to_grey=args.hspc_rgb_to_grey,
                         batch_size = args.batch_size,
                         fract_cell_threshold = 0.7,
                         mask_type = "hspc",
                         implementation = "Unet",
                         save_prob_maps = True)
                          
            cht_proc.assemble_probs_per_dir(image_dir = Path(inf_dir) / "crop_and_rotated", 
                                            patch_dir = Path(inf_dir) / "patches",
                                            cht_final_dim = args.cht_final_dim,
                                            validation = False,
                                            cellprob_thresholds = [0.5],
                                            med_cell_area = args.med_cell_area,
                                            ninety_five_perc_area = args.ninety_five_perc_area)
        
            
      
      

