## training same combined data on micro-sam finetuned model 
## CONDA ENV -- micro-sam_env --- just ran -- conda install -c conda-forge micro_sam
## source:: https://github.com/computational-cell-analytics/micro-sam/blob/master/notebooks/sam_finetuning.ipynb


## scatch for stardist training -- uses tensorflow and conda-env stardist_env
import warnings
warnings.filterwarnings("ignore")
import os
from glob import glob
from IPython.display import FileLink
from typing import Union, Tuple, Optional

import numpy as np
import imageio.v3 as imageio
from matplotlib import pyplot as plt
from skimage.measure import label as connected_components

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
import train_micro_sam as trmicro
import argparse

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc

## -----------------------instance segmentation function------------------------
def comb_img_run_agree(original_dir : Union[str, Path],
                      inference_dir: Union[str, Path],
                      patch_height: int,
                      cht_final_dim: Optional[int] = None,
                      needed_exts: Optional[Sequence[str]] = None,
                      tf_dict: Optional[dict] = None,           
                      keyword: str = "modelname"):

    original_dir = Path(original_dir).expanduser().resolve()
    assert original_dir.exists(), f"Directory: {image_dir} does not exist"
    
    inf_dir = Path(inference_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)

    utils.copy_new_dir(original_dir, inf_dir, needed_exts = needed_exts, tf_dict = tf_dict)

    _, _, roi_df = cht_proc.dir_image_proc_cht(root_dir=inf_dir,
                                              cht_train_dir= inf_dir / "crop_and_rotated",
                                              patch_dir= inf_dir / "patches",
                                              patch_height=patch_height,
                                              cht_final_dim=cht_final_dim,
                                              print_img=False,
                                              create_weight_maps=False,
                                              rotation_marigin=None)  
                                              
    roi_csv_path = inf_dir / f"{keyword}_roi.csv"
    if isinstance(roi_df, pd.DataFrame):
        roi_df.to_csv(roi_csv_path, index=False)
                                              
    return roi_csv_path

## -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stitch per-patch predictions to full images, compute metrics, then annotator agreement."
    )
    p.add_argument("--image_dir", required=True, type=str, help="Full-size images directory.")
    p.add_argument("--patch_dir", required=True, type=str, help="Patches directory (with *_inst.npy per patch).")
    p.add_argument("--roi_dir",   required=True, type=str, help="Directory with annotator ROIs.")
    p.add_argument("--roi_df_path", required=True, type=str, help="CSV with ROI metadata.")
    p.add_argument("--cht_final_dim", required=True, type=int, help="Target stitched width (or dim your assembler expects).")
    p.add_argument("--name_of_annotator", default="joandoe", type=str, help="Annotator name.")
    # boolean flag (Py3.9+)
    p.add_argument("--cellprob_thresholds", default="0.5", type=str,
                   help="Comma-separated thresholds, e.g. '0.25,0.5,0.75'.")
    p.add_argument("--med_cell_area", default=9.8, type=float, help="Median cell area.")
    p.add_argument("--ninety_five_perc_area", default=17.0, type=float, help="95th percentile area.")
    p.add_argument("--keyword", default="modename", type=str, help="Foud model type for annotaiton:Subfolder name under 'stitched/'.")
    return p

def cli(args: argparse.Namespace) -> int:
    # Resolve paths
    image_dir = Path(args.image_dir).expanduser().resolve()
    patch_dir = Path(args.patch_dir).expanduser().resolve()
    roi_dir   = Path(args.roi_dir).expanduser().resolve()
    roi_df    = Path(args.roi_df_path).expanduser().resolve()

    csv_out = comb_img_run_agree(
        image_dir=image_dir,
        patch_dir=patch_dir,
        roi_dir=roi_dir,
        roi_df_path=roi_df,
        cht_final_dim=int(args.cht_final_dim),
        name_of_annotator=args.name_of_annotator,
        validation=bool(args.validation),
        cellprob_thresholds=_parse_floats(args.cellprob_thresholds),
        med_cell_area=float(args.med_cell_area),
        ninety_five_perc_area=float(args.ninety_five_perc_area),
        keyword=args.keyword,
    )
    print(f"[OK] Saved stitched metrics CSV: {csv_out}")
    return 0

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

if __name__ == "__main__":
    raise SystemExit(main())
