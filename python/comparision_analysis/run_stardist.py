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
from csbdeep.utils import normalize
from math import ceil
from time import gmtime, strftime
from random import sample
from PIL import Image
from pathlib import Path
import skimage.io as io
import torch 
import torch.nn.functional as F

from stardist import fill_label_holes, random_label_cmap, relabel_image_stardist, calculate_extents, gputools_available
from stardist.matching import matching, matching_dataset
from stardist.models import Config2D, StarDist2D, StarDistData2D

import foundational_model_utils as found_utils ## from same directory

import argparse

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils

def run_stardist(patch_dir: str,
                 model_dir: str,
                 local_name: str = "stardist_vers_fluo_finetune",
                 final_hw: int = 256,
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

    stems = sorted({
        p.stem for p in patch_dir.glob("*.png")
        if not p.name.endswith(("_mask.png", "_cellseg.png", "_croprot.png", "_full.png"))
    })

    roots, data = found_utils.label_data_extract_patch(patch_dir = patch_dir, 
                                                       final_hw = final_hw, 
                                                       as_gray = as_gray,
                                                       labelled = False)

    # map root name to original image and find height width
    orig_hw = {}
    for stem in stems:
        img0 = io.imread(patch_dir / f"{stem}.png")
        orig_hw[stem] = img0.shape[:2]  # (Hinit,Winit)
                                                       
                                                       
    axis_norm = (0,1)   ## normalize channels independently
    data = [normalize(t,1,99.8,axis=axis_norm) for t in tqdm(data)]

    out_paths = []
    for root, arr in tqdm(list(zip(roots, data)), total=len(data)):
        stem = Path(root).stem
        H0, W0 = orig_hw[stem]

        inst = model.predict_instances(
            arr,
            n_tiles=model._guess_n_tiles(arr),
            show_tile_progress=False
        )[0]  # (final_hw, final_hw)

        # Resize prediction back to original size (nearest!)
        inst_t = torch.from_numpy(inst.astype(np.float32))[None, None]  # 1,1,H,W
        inst_dn = F.interpolate(inst_t, size=(H0, W0), mode="nearest")
        inst_np = inst_dn.squeeze(0).squeeze(0).cpu().numpy().astype(np.int32)

        inst_path = patch_dir / f"{stem}_inst.npy"
        np.save(str(inst_path), inst_np)
        out_paths.append(str(inst_path))

    return out_paths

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
        "--final_hw",
        default=256,
        type=int,
        help="Final dimensions scaled to for running Stardist (default 256)."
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
        final_hw=int(args.final_hw),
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
