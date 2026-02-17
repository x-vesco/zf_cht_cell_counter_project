
import os
from glob import glob
from typing import Union, Tuple, Optional
import numpy as np
from matplotlib import pyplot as plt
import torch

## start of our specific imports
from pathlib import Path
from PIL import Image 
import skimage.io as io
import torch.nn.functional as F
from skimage.segmentation import relabel_sequential
from time import gmtime, strftime
import sys
import pandas as pd
from shutil import copy2
from math import ceil
from typing import Iterable
import foundational_model_utils as found_utils ## from same directory
import argparse

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc
from zf_cht_cell_counter import a06_deployed_loops as unf

## -----------------------instance segmentation function------------------------
def prep_patches(original_dir : Union[str, Path],
                      inference_dir: Union[str, Path],
                      patch_height: int,
                      cht_final_dim: Optional[int] = None,
                      keyword: str = "modelname"):
    ## these are the exact vars from run_unet
    cht_model_path = "/workspace/ai_imaging_models/models/keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth"
    cht_model_arch = "Unet"
    cht_aug_type = "original"
    cht_rgb_to_grey = "stdgreyconv"   


    original_dir = Path(original_dir).expanduser().resolve()
    assert original_dir.exists(), f"Directory: {image_dir} does not exist"
    
    inf_dir = Path(inference_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)

    utils.copy_new_dir(original_dir, inf_dir, needed_exts = None)

    ## running same default unet
    unf.run_unet(model_path = cht_model_path,
                root_dir = inf_dir,
                output_path = inf_dir,
                aug_type = cht_aug_type,
                rgb_to_grey= cht_rgb_to_grey,
                batch_size = 1,
                fract_cell_threshold = 0.7,
                mask_type = "tail",
                implementation = cht_model_arch,
                save_prob_maps = False, 
                cellprob_threshold = 0.60)

    _, _, roi_df = cht_proc.dir_image_proc_cht(root_dir=inf_dir,
                                              cht_train_dir= inf_dir / "crop_and_rotated",
                                              patch_dir= inf_dir / "patches",
                                              patch_height=patch_height,
                                              cht_final_dim=cht_final_dim,
                                              print_img=False,
                                              create_weight_maps=False,
                                              rotation_marigin=None)  
                                              
    roi_csv_path = inf_dir / f"{os.path.basename(str(inf_dir))}_roi.csv"
    if isinstance(roi_df, pd.DataFrame):
        roi_df.to_csv(roi_csv_path, index=False)
                                              
    return roi_csv_path

## -----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="prep_patches",
        description="Copy originals, crop/rotate, make patches, and write ROI CSV."
    )
    p.add_argument("--original_dir", required=True, type=str,
                   help="Directory of original full-size images.")
    p.add_argument("--inference_dir", required=True, type=str,
                   help="Working/output directory (creates crop_and_rotated/, patches/, and ROI CSV).")
    p.add_argument("--patch_height", required=True, type=int,
                   help="Patch height (pixels).")
    p.add_argument("--cht_final_dim", default=None, type=int,
                   help="Optional final square dim for CHT (e.g., 1024).")
    return p

def cli(args: argparse.Namespace) -> int:

    roi_csv = prep_patches(
        original_dir=args.original_dir,
        inference_dir=args.inference_dir,
        patch_height=int(args.patch_height),
        cht_final_dim=(int(args.cht_final_dim) if args.cht_final_dim is not None else None)
    )
    print(f"ROI CSV written to: {roi_csv}")
    return 0

def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

if __name__ == "__main__":
    raise SystemExit(main())
