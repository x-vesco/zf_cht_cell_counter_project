## scatch for stardist training -- uses tensorflow and conda-env stardist_env
from __future__ import print_function, unicode_literals, absolute_import, division
import sys
import os
import numpy as np
import json
from typing import Optional, Union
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
from datetime import datetime 

from stardist import fill_label_holes, random_label_cmap, relabel_image_stardist, calculate_extents, gputools_available
from stardist.matching import matching, matching_dataset
from stardist.models import Config2D, StarDist2D, StarDistData2D

import argparse

current_dir = os.path.dirname(__file__)
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)
from benchmark_comp.benchmark_utils import (
  create_inference_lists, 
  resize_instance_mask_to_hw, 
  load_run_bundle, 
  start_inference_record, 
  joint_measure_compute
  )
  
STARDIST_MIN_EDGE = 32

def scale_n_tiles_for_batch_factor(n_tiles, batch_factor: int, n_dim: int):
    """Scale StarDist n_tiles as if train_batch_size increased by batch_factor.

    StarDist guesses tiles as ceil(size / (patch_size * train_batch_size **
    (1 / n_dim))).  For an OOM/capacity sweep, ``batch_factor`` is treated as
    a relative increase in that batch-size term, so spatial tile counts shrink
    by batch_factor ** (1 / n_dim).  The resulting n_tiles values remain
    positive integers for ``predict_instances``.
    """
    batch_factor = max(1, int(batch_factor))
    root = float(batch_factor) ** (1.0 / float(max(1, int(n_dim))))
    def _scale_one(tile):
        return max(1, int(np.ceil(float(tile) / root)))
    if isinstance(n_tiles, int):
        return _scale_one(n_tiles)
    return tuple(_scale_one(tile) for tile in n_tiles)
  
def pad_image_to_min_edge(img: np.ndarray, min_edge: int = STARDIST_MIN_EDGE):
    """Pad a 2D/HWC image to StarDist's minimum edge, returning crop slices."""
    h, w = img.shape[:2]
    pad_h = max(0, int(min_edge) - int(h))
    pad_w = max(0, int(min_edge) - int(w))
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    if img.ndim == 2:
        pad_width = ((top, bottom), (left, right))
        crop_slices = (slice(top, top + h), slice(left, left + w))
    else:
        pad_width = ((top, bottom), (left, right), (0, 0))
        crop_slices = (slice(top, top + h), slice(left, left + w))
    return np.pad(img, pad_width, mode="constant"), crop_slices

def run_stardist(input_dir: str,
                 model_dir: str,
                 rgb_to_grey: str,
                 final_hw: Optional[int], 
                 scale_factor: Optional[float],
                 local_name: str = "stardist_vers_fluo_finetune",
                 use_gpu: bool = True,
                 batch_size: int = 1):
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
    ## need date
    mdy = strftime("%m%d%Y", gmtime())
    ## StarDist inference currently runs one image at a time. ``batch_size`` is
    ## accepted so benchmark sweeps can share a common interface across models.
    model_dir = Path(model_dir).expanduser().resolve()
    input_dir = Path(input_dir).expanduser().resolve()
    assert input_dir.exists(), f"INPUT DIR {input_dir} does not exist"

    n_tiles_factor = max(1, int(batch_size))
    record = start_inference_record(
        model_name="stardist",
        input_dir=input_dir,
        extra_config={
            "model_dir": str(model_dir),
            "local_name": local_name,
            "batch_size": int(batch_size),
            "effective_batch_size": 1,
            "stardist_n_tiles_batch_factor": n_tiles_factor,            
            "use_gpu": bool(use_gpu),
        },
    )
    
    model = StarDist2D(None, name=local_name, basedir=str(model_dir)) ## reload model
    
    ## data (List[np.ndarray]): image arrays either HW or HWC where C=3
    ## roots (List[str]) list of image file paths.
    ## orig_hw (List[Tuple[int, int]]): original hw of image
    data, roots, orig_hw = create_inference_lists(
                            inf_dir=input_dir,
                            rgb_to_grey=rgb_to_grey,
                            final_hw=final_hw,
                            scale_factor=scale_factor,
                            model_family="stardist",                            
                            axis="HWC",
                            squeeze_img=True,
                    )

    axis_norm = (0,1)   ## normalize channels independently
    data = [normalize(t,1,99.8,axis=axis_norm) for t in tqdm(data)]

    out_paths = []
    for img, root, oghw in tqdm(list(zip(data, roots, orig_hw)), total=len(data)):
        stem = Path(root).stem
        padded_img, crop_slices = pad_image_to_min_edge(img)
        
        guessed_n_tiles = model._guess_n_tiles(padded_img)
        n_tiles = scale_n_tiles_for_batch_factor(
            guessed_n_tiles,
            batch_factor=n_tiles_factor,
            n_dim=int(getattr(model.config, "n_dim", 2)),
        )
        print(f"[INFO] StarDist {stem}: guessed_n_tiles={guessed_n_tiles}, n_tiles_batch_factor={n_tiles_factor}, n_tiles={n_tiles}")        
        pred_padded, _ = model.predict_instances(
            padded_img,
            n_tiles=n_tiles,
            show_tile_progress=False,
            )
        pred = pred_padded[crop_slices]

        # Resize prediction back to original size (nearest!)
        pred = resize_instance_mask_to_hw(pred, hw=oghw)
        
        inst_path = input_dir / f"{stem}_inst.npy"
        np.save(str(inst_path), pred)
        out_paths.append(str(inst_path))
        
    joint_measure_compute(
        rec=record,
        n_images=len(out_paths),
        outputs=out_paths,
        out_path=input_dir / "infer_record_stardist.json",
    )
    return out_paths
  
def run_stardist_from_json(*, run_json: Path, input_dir: Path, batch_size: int = 1):
    bundle = load_run_bundle(Path(run_json).expanduser().resolve())
    derived = bundle.get("derived", {})
    cfg_args = bundle.get("args", {})
    model_dir = derived.get("model_dir_resolved") or cfg_args.get("model_dir")
    local_name = derived.get("local_name") or cfg_args.get("local_name") or "stardist_vers_fluo_finetune"
    rgb_to_grey = derived.get("rgb_to_grey") or cfg_args.get("rgb_to_grey") or "pick_red"
    final_hw = derived.get("final_hw") if "final_hw" in derived else cfg_args.get("final_hw", 256)
    scale_factor = derived.get("scale_factor") if "scale_factor" in derived else cfg_args.get("scale_factor", None)
    if model_dir is None:
        raise RuntimeError("Could not find model_dir in run_json.json (derived.model_dir_resolved or args.model_dir).")
    return run_stardist(
        input_dir=str(input_dir),
        model_dir=str(model_dir),
        local_name=local_name,
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        batch_size=int(batch_size),
    )
    
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stardist inference on a patch directory and write *_inst.npy predictions."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        type=str,
        help="Directory containing patches (PNG + optional *_mask.png / *_seg.npy)."
    )
    parser.add_argument(
        "--run_json",
        type=str,
        required=True,
        help="Path to run_config.json produced during training."
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Optional override output dir. Default: input_dir"
    )
    parser.add_argument("--batch_size", type=int, default=1, help="StarDist relative batch factor around model._guess_n_tiles(img); larger values use fewer/larger tiles.")    
    return parser

def cli(args: argparse.Namespace) -> int:
    run_cfg_path = Path(args.run_json).expanduser().resolve()
    bundle = load_run_bundle(run_cfg_path)
    input_dir = Path(args.input_dir).expanduser().resolve()

    assert input_dir.exists(), f"[ERROR] input_dir does not exist: {input_dir}"

    derived = bundle.get("derived", {})
    cfg_args = bundle.get("args", {})
    model_dir = derived.get("model_dir_resolved") or cfg_args.get("model_dir")
    local_name = derived.get("local_name") or cfg_args.get("local_name") or "stardist_vers_fluo_finetune"
    rgb_to_grey = derived.get("rgb_to_grey") or cfg_args.get("rgb_to_grey") or "pick_red"
    final_hw = derived.get("final_hw") if "final_hw" in derived else cfg_args.get("final_hw", 256)
    scale_factor = derived.get("scale_factor") if "scale_factor" in derived else cfg_args.get("scale_factor", None)

    if model_dir is None:
        raise RuntimeError("Could not find model_dir in run_json.json (derived.model_dir_resolved or args.model_dir).")

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else run_cfg_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # call inference function
    out_paths = run_stardist(input_dir=input_dir,
                             model_dir=model_dir,
                             local_name=local_name,
                             rgb_to_grey=rgb_to_grey,
                             final_hw=final_hw, 
                             scale_factor=scale_factor,
                             batch_size=int(args.batch_size)
                             )

    # inference record
    infer_record = {
        "run_json": str(run_cfg_path),
        "n_images": len(out_paths),
        "model_dir": str(model_dir),
        "local_name": local_name,
        "rgb_to_grey": rgb_to_grey,
        "final_hw": final_hw,
        "scale_factor": scale_factor,
        "outputs": list(map(str, out_paths)),
        "timestamp_local": datetime.now().isoformat(timespec="seconds"),
    }
    with open(out_dir / f"infer_record_stardist.json", "w") as f:
        json.dump(infer_record, f, indent=2)
    print(f"[INFO] wrote {len(out_paths)} predictions into {out_dir}")
    return 0

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = build_parser().parse_args(argv)
    if args.out_dir is None:
        args.out_dir = args.input_dir
    return cli(args)

if __name__ == "__main__":
    raise SystemExit(main())
