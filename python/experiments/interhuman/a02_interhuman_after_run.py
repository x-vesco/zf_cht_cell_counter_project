## training same combined data on micro-sam finetuned model 
## CONDA ENV -- micro-sam_env --- just ran -- conda install -c conda-forge micro_sam
## source:: https://github.com/computational-cell-analytics/micro-sam/blob/master/notebooks/sam_finetuning.ipynb


## scatch for stardist training -- uses tensorflow and conda-env stardist_env
import warnings
warnings.filterwarnings("ignore")
import os
from glob import glob
from typing import Union, Tuple, Optional, Sequence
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

import argparse

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.eval.annotator_agreement import compute_annot_agreement_hungarian
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.delployed_loops.run import run_unet
from zf_cht_cell_counter.postproc.assemble import assemble_probs_per_dir

## -----------------------instance segmentation function------------------------
def comb_img_run_agree(inf_dir : Union[str, Path],
                        roi_dir: Union[str, Path],
                        roi_df_path: Union[str, Path],
                        cht_final_dim: int,
                        name_of_annotator: str = "joandoe",
                        validation: bool = False,
                        cellprob_thresholds: Optional[Sequence[float]] = None,
                        med_cell_area: float =  9.8,
                        ninety_five_perc_area: float = 17,
                        keyword: str = "modelname"):
                          

    if cellprob_thresholds is None:
        cellprob_thresholds = [0.5]

    inf_dir = Path(inf_dir).expanduser().resolve()
    assert inf_dir.exists(), f"Directory: {inf_dir} does not exist"
    
    roi_dir = Path(roi_dir).expanduser().resolve()
    assert roi_dir.exists(), f"Directory: {roi_dir} does not exist"

    roi_df_path = Path(roi_df_path).expanduser().resolve()
    assert roi_df_path.exists(), f"Directory: {roi_df_path} does not exist"
    roi_df = pd.read_csv(roi_df_path)
    
    full_cellcounts_csv = assemble_probs_per_dir(image_dir = str(inf_dir / "crop_and_rotated"), 
                                                          patch_dir = str(inf_dir / "patches"),
                                                          cht_final_dim = int(cht_final_dim),
                                                          validation = bool(validation),
                                                          cellprob_thresholds = list(cellprob_thresholds),
                                                          med_cell_area = med_cell_area,
                                                          ninety_five_perc_area = ninety_five_perc_area,
                                                          ext_interest =  "_inst.npy",
                                                          cutoff = None
                                                          )

    compute_annot_agreement_hungarian(roi_dir = str(roi_dir), 
                          root_dir = str(inf_dir / "stitched"), 
                          simp_npy = True, 
                          name_of_annotator = name_of_annotator,
                          print_overlap_img = True, 
                          min_pos_dis = 3,
                          cht_rot_df = roi_df,
                          comp_ext = "_inst.npy",
                          ground_truth = "roi_dir",
                          save_dir = "root_dir")

## -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stitch per-patch predictions to full images, compute metrics, then annotator agreement."
    )
    p.add_argument("--inf_dir", required=True, type=str, help="Inference Directory.")
    p.add_argument("--roi_dir",   required=True, type=str, help="Directory with annotator ROIs.")
    p.add_argument("--roi_df_path", required=True, type=str, help="CSV with ROI metadata.")
    p.add_argument("--cht_final_dim", required=True, type=int, help="Target stitched width (or dim your assembler expects).")
    p.add_argument("--name_of_annotator", default="joandoe", type=str, help="Annotator name.")
    p.add_argument('--validation', type=bool, default=False,
                        help="Use validation-mode metrics (default: False).")
    p.add_argument("--med_cell_area", default=9.8, type=float, help="Median cell area.")
    p.add_argument("--ninety_five_perc_area", default=17.0, type=float, help="95th percentile area.")
    p.add_argument("--keyword", default="modelname", type=str, help="Found model type for annotation: Subfolder name under 'stitched/'.")
    return p

def cli(args: argparse.Namespace) -> int:
    # using pathlib
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    roi_dir = Path(args.roi_dir).expanduser().resolve()
    roi_df  = Path(args.roi_df_path).expanduser().resolve()

    csv_out = comb_img_run_agree(
        inf_dir=inf_dir,
        roi_dir=roi_dir,
        roi_df_path=roi_df,
        cht_final_dim=int(args.cht_final_dim),
        name_of_annotator=args.name_of_annotator,
        validation=bool(args.validation),
        cellprob_thresholds= None,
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
