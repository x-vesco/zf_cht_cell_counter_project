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

import argparse

current_dir = os.path.dirname(__file__)
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)
from benchmark_comp.benchmark_utils import create_inference_lists

def run_stardist(inf_dir: str,
                 model_dir: str,
                 local_name: str = "stardist_vers_fluo_finetune",
                 rgb_to_grey: str,
                 final_hw: Optional[int], 
                 scale_factor: Optional[float],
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
    inf_dir = Path(inf_dir).expanduser().resolve()
    assert inf_dir.exists(), f"INF DIR {inf_dir} does not exist"

    model = StarDist2D(None, name=local_name, basedir=str(model_dir)) ## reload model
    
    ## data (List[np.ndarray]): image arrays either HW or HWC where C=3
    ## roots (List[str]) list of image file paths.
    ## orig_hw (List[Tuple[int, int]]): original hw of image
            Original (H, W) dimensions before resizing.
    data, roots, orig_hw = create_inference_lists(
                            inf_dir=inf_dir,
                            rgb_to_grey=rgb_to_grey,
                            final_hw=final_hw
                            scale_factor=scale_factor,
                            axis="HWC",
                            squeeze_img=True,
                    )

    axis_norm = (0,1)   ## normalize channels independently
    data = [normalize(t,1,99.8,axis=axis_norm) for t in tqdm(data)]

    out_paths = []
    for arr, root, oghw in tqdm(list(zip(data, roots, orig_hw)), total=len(data)):
        stem = Path(root).stem
        H0, W0 = oghw

        inst = model.predict_instances(
            arr,
            n_tiles=model._guess_n_tiles(arr),
            show_tile_progress=False
        )[0]  # (final_hw, final_hw)

        # Resize prediction back to original size (nearest!)
        inst_t = torch.from_numpy(inst.astype(np.float32))[None, None]  # 1,1,H,W
        inst_dn = F.interpolate(inst_t, size=(H0, W0), mode="nearest")
        inst_np = inst_dn.squeeze(0).squeeze(0).cpu().numpy().astype(np.int32)

        inst_path = inf_dir / f"{stem}_inst.npy"
        np.save(str(inst_path), inst_np)
        out_paths.append(str(inst_path))

    return out_paths

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stardist inference on a patch directory and write *_inst.npy predictions."
    )
    parser.add_argument(
        "--inf_dir",
        required=True,
        type=str,
        help="Directory containing patches (PNG + optional *_mask.png / *_seg.npy)."
    )
    p.add_argument("--run_config", type=str, required=True,
                   help="Path to run_config.json produced during training.")
    p.add_argument("--out_dir", type=str, default=None,
                   help="Optional override output dir. Default: alongside run_config.json")
    return parser
  
def load_run_config(run_config_path: Union[str, Path]) -> dict:
    run_config_path = Path(run_config_path).expanduser().resolve()
    with open(run_config_path, "r") as f:
        cfg = json.load(f)
    return cfg, run_config_path
  
def cli(args: argparse.Namespace) -> int:
    cfg, run_cfg_path = load_run_config(args.run_config)
    inf_dir = Path(args.inf_dir).expanduser().resolve()

    assert inf_dir.exists(), f"[ERROR] inf_dir does not exist: {inf_dir}"

    derived = cfg.get("derived", {})
    cfg_args = cfg.get("args", {})
    model_dir = derived.get("model_dir_resolved") or cfg_args.get("model_dir")
    local_name = derived.get("local_name") or cfg_args.get("local_name") or "stardist_vers_fluo_finetune"
    rgb_to_grey = derived.get("rgb_to_grey") or cfg_args.get("rgb_to_grey") or "pick_red"
    final_hw = derived.get("final_hw") if "final_hw" in derived else cfg_args.get("final_hw", 256)
    scale_factor = derived.get("scale_factor") if "scale_factor" in derived else cfg_args.get("scale_factor", None)

    if model_dir is None:
        raise RuntimeError("Could not find model_dir in run_config.json (derived.model_dir_resolved or args.model_dir).")

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else run_cfg_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # call inference function
    out_paths = run_stardist(inf_dir=inf_dir,
                             model_dir=model_dir,
                             local_name=local_name,
                             rgb_to_grey=rgb_to_grey,
                             final_hw=final_hw, 
                             scale_factor=scale_factor
                             )

    # inference record
    infer_record = {
        "run_config": str(run_cfg_path),
        "split": split,
        "n_images": len(raw_paths),
        "model_dir": str(model_dir),
        "local_name": local_name,
        "rgb_to_grey": rgb_to_grey,
        "final_hw": final_hw,
        "scale_factor": scale_factor,
        "outputs": list(map(str, out_paths)),
        "timestamp_local": datetime.now().isoformat(timespec="seconds"),
    }
    with open(out_dir / f"infer_record_{split}.json", "w") as f:
        json.dump(infer_record, f, indent=2)
    print(f"[INFO] wrote {len(out_paths)} predictions into {out_dir}")
    return 0

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

if __name__ == "__main__":
    raise SystemExit(main())
