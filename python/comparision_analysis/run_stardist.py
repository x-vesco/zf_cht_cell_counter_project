## scatch for stardist training -- uses tensorflow and conda-env stardist_env
from __future__ import print_function, unicode_literals, absolute_import, division
import sys
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from glob import glob
from tqdm import tqdm
import pandas as pd
from csbdeep.utils import Path, normalize
from math import ceil
from time import gmtime, strftime
from random import sample
from PIL import Image

from stardist import fill_label_holes, random_label_cmap, relabel_image_stardist, calculate_extents, gputools_available
from stardist.matching import matching, matching_dataset
from stardist.models import Config2D, StarDist2D, StarDistData2D
import foundational_model_utils as found_utils ## from same directory
import torch 
import torch.nn.functional as F

import argparse

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils

def run_stardist(patch_dir: str,
                 model_dir: str,
                 local_name: str = "stardist_vers_fluo_finetune",
                 scale_factor: int = 2,
                 as_gray: bool = True,
                 use_gpu: bool = True):
    '''
    args:
      starting_model_name (str): name of stardist starting model (default: 2D_versatile_fluo)
      model_dir (str): chosen directory to save stardist model
      local_name (str): model name in chosen model_dir
      use_gpu (bol): var if gpu with gpu_tools available for training/inference
    returns:
      model: returns stardist model so do not have to reload for validation images
      comb_df (pd array): instance segmentation dataframe
    '''    
    ## need date 
    mdy = strftime("%m%d%Y", gmtime()) 
    ## actual intervals of our epochs                      
    model_dir = Path(model_dir).expanduser().resolve()
    patch_dir = Path(patch_dir).expanduser().resolve()
    assert patch_dir.exists(), f"PATCH DIR {patch_dir} does not exist"
    pths = [] ## getting paths of new "_inst.npy"                                       
  
    model = StarDist2D(None, name=local_name, basedir=str(model_dir)) ## reload model

    roots, data = found_utils.label_data_extract_patch(patch_dir = patch_dir, 
                                                       scale_factor = scale_factor, 
                                                       as_gray = as_gray,
                                                       labelled = False)
                                                       
    axis_norm = (0,1)   ## normalize channels independently
    data = [normalize(t,1,99.8,axis=axis_norm) for t in tqdm(data)]

    for path, arr in tqdm(zip(roots, data), total=len(data)):
        inst = model.predict_instances(arr, n_tiles=model._guess_n_tiles(arr), show_tile_progress=False)[0]
        Hs, Ws = inst.shape
        print(Hs, Ws)
        H0 = int(round(Hs / scale_factor))
        W0 = int(round(Ws / scale_factor))
        assert H0 == W0, f"{H0} height must equal {W0} width"
        inst_t  = torch.from_numpy(inst)[None, None].float()  # 1,1,H',W'
        inst_dn = F.interpolate(inst_t, size=(H0, W0), mode='nearest')
        inst_np = inst_dn.squeeze().cpu().numpy().astype(np.int32)

        stem = Path(path).stem
        inst_path = patch_dir / f"{stem}_inst.npy"
        np.save(inst_path, inst_np)
        if inst_path.exists():
            print(f"Instance Seg saved at {inst_path.name}")
        pths.append(str(inst_path))
    
    return pths    


import argparse
from pathlib import Path

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stardist inference on a patch directory and write *_inst.npy predictions."
    )
    parser.add_argument(
        "--patch_dir",
        required=True,
        type=str,
        help="Directory containing patches (PNG + optional *_mask.png / *_seg.npy)."
    )
    parser.add_argument(
        "--model_dir",
        required=True,
        type=str,
        help="Directory containing the trained Stardist model (basedir for `local_name`)."
    )
    parser.add_argument(
        "--local_name",
        default="stardist_vers_fluo_finetune",
        type=str,
        help="Local Stardist model name (the 'name' inside model_dir/basedir)."
    )
    parser.add_argument(
        "--scale_factor",
        default=2,
        type=int,
        help="Pre-scaling factor applied to input patches during preprocessing."
    )
    parser.add_argument(
            "--as_gray",
            default=True,
            type=lambda s: s.lower() in {"1","true","t","yes","y"},
            help="Convert input to grayscale before prediction (default: True). Pass 'false' to disable."
        )
    return parser

def cli(args: argparse.Namespace) -> int:
    patch_dir = Path(args.patch_dir).expanduser().resolve()
    model_dir = Path(args.model_dir).expanduser().resolve()

    assert patch_dir.exists(), f"[ERROR] patch_dir does not exist: {patch_dir}"
    assert model_dir.exists(), f"[ERROR] model_dir does not exist: {model_dir}"

    # call your inference function
    run_stardist(
        patch_dir=str(patch_dir),
        model_dir=str(model_dir),
        local_name=args.local_name,
        scale_factor=int(args.scale_factor),
        as_gray=bool(args.as_gray),
        use_gpu=True,
    )
    return 0

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

if __name__ == "__main__":
    raise SystemExit(main())
