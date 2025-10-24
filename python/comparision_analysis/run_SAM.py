## Purpose: To find which parameters described in cellpose are most suitable to create cellpose model of **high-res** data
## these images are much larger -- dim = 5076Wx2467H (pixels)
## importing necessary packages 
import os 
import numpy as np
import matplotlib.pyplot as plt
from cellpose import models, core, io, plot, metrics, utils, train
from cellpose.io import imread
import matplotlib.pyplot as plt
import random 
import pandas as pd
import datetime
from PIL import Image
from pathlib import Path
from tqdm import trange
import random
import shutil
import re
from skimage.measure import regionprops, label
import sys 
from typing import Union, Tuple, Optional
import argparse

## torch for interpolation
import torch.nn.functional as F
import torch

## to get correct patches
import foundational_model_utils as found_utils

## area code of Ohio State
random.seed(43210)

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils


## formula to calculate overall accuracy for each epoch
def calculate_overall_accuracy(exp, cal):
    if len(exp) != len(cal):
        raise ValueError("Lengths of experimental and calculated data do not match.")
    return sum(100 * (1 - abs((c - e) / e)) for e, c in zip(exp, cal)) / len(exp)

## to get metrics
def flatten_average_precision(masks_true, masks_pred, thresholds):
    """
    wrapper function to find mean average precision (ap), true positives (tp), false positives (fn), and false negatives (fn)
    args:
        masks_true: list of np.darray(s) : ground true masks
        masks_pred: list of np.darray(s) : predicted masks
        thresholds (list): list of IOU thresholds for each evaluation
    returns:
        prec_results_dict (dict): a dictionary where each metrics, threshold pair is a name and values are metrics -- recall and f1 score are also calculated
    note: cellpose, metrics needs to be loaded
    """
    ap, tp, fp, fn = metrics.average_precision(masks_true, masks_pred, thresholds)
    tp_mean = tp.mean(axis=0)
    fp_mean = fp.mean(axis=0)
    fn_mean = fn.mean(axis=0)
    prec_results_dict = {}
    for i, th in enumerate(thresholds):
        ap_sum = tp_mean[i] / (tp_mean[i] + fp_mean[i]) if (tp_mean[i] + fp_mean[i]) > 0 else 0
        recall = tp_mean[i] / (tp_mean[i] + fn_mean[i]) if (tp_mean[i] + fn_mean[i]) > 0 else 0
        f1_score = (2 * ap_sum * recall) / (ap_sum + recall) if (ap_sum+ recall) > 0 else 0
        prec_results_dict[f"tp_{th}"] = tp_mean[i]
        prec_results_dict[f"fp_{th}"] = fp_mean[i]
        prec_results_dict[f"fn_{th}"] = fn_mean[i]
        prec_results_dict[f"ap_{th}"] = ap_sum
        prec_results_dict[f"recall_{th}"] = recall
        prec_results_dict[f"f1_score_{th}"] = f1_score

    return(prec_results_dict)


from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from cellpose import models


def run_SAM(test_dir : Union[str, Path],
            pred_path: Optional[Union[str, Path]] = None,
            pretrained_model: str = "latest.pth",
            flow_threshold: float = 1.0,
            scale_factor: int = 2,
            cellprob_threshold: float = -0.5):

    test_dir = Path(test_dir).expanduser().resolve()
    assert test_dir.exists(), f"Directory: {test_dir} does not exist"
    
    pretrained_model = Path(pretrained_model).expanduser().resolve()
    assert pretrained_model.exists(), f"{pretrained_model} file not found"
    
    if pred_path is not None:
        pred_path = Path(pred_path).expanduser().resolve()
        if not pred_path.exists():
            pred_path.mkdir(parents=True, exist_ok=True)
    
    test_roots, test_data, _, test_mask_data = found_utils.label_data_extract_patch(
        test_dir,
        scale_factor=scale_factor,
        as_gray=False
    )
    
    # pass in model
    model = models.CellposeModel(gpu=True, pretrained_model = str(pretrained_model))
    
    # run it!
    test_pred_masks, test_flows, test_styles = model.eval(
        test_data,
        min_size=3,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold
    )
    
    for img, img_path, pred, cht_mask in zip(test_data, test_roots, test_pred_masks, test_mask_data):

        # Ensure int array
        pred = pred.astype(np.int32, copy=False)

        ## resizing to og image to save
        img_og = io.imread(str(test_dir / img_path))
        H, W = img_og.shape[:2]
        max_dim = max(H, W)
        
        pred = pred * (cht_mask > 0)
        
        if float(scale_factor) != 1.0:
            pred_t = torch.from_numpy(pred)[None, None].float()   
            pred_dn = F.interpolate(pred_t, size=(max_dim, max_dim), mode="nearest")
            pred = pred_dn.squeeze(0).squeeze(0).cpu().numpy().astype(np.int32, copy=False)
    
        # Save as <basename>_inst.npy
        base = Path(img_path).stem
        if pred_path is None:
            dst_inst = test_dir / f"{base}_inst.npy"
        else:
            dst_inst = pred_path / f"{base}_inst.npy"

        np.save(dst_inst, pred, allow_pickle=False)
        ## saving each other file
        if pred_path is not None:
            for e in (".png", "_seg.npy", "_mask.png"):
                src = test_dir / f"{base}{e}"
                if src.exists():
                    shutil.copy2(src, pred_path / f"{base}{e}")

        print(f"[OK] {dst_inst}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run Cellpose on a test directory and write *_inst.npy predictions."
    )
    p.add_argument("--test_dir", required=True, type=str,
                   help="Directory containing test patches.")
    p.add_argument("--pred_path", default=None, type=str,
                   help="Output directory for <basename>_inst.npy (defaults to test_dir).")
    p.add_argument("--pretrained_model", required=True, type=str,
                   help="Path to Cellpose weights (.pth).")
    p.add_argument("--flow_threshold", default=1.0, type=float,
                   help="Flow threshold (higher -> fewer cells). Default: 1.0")
    p.add_argument("--cellprob_threshold", default=-0.5, type=float,
                   help="Cell probability threshold (lower -> more cells). Default: -0.5")
    p.add_argument("--scale_factor", default=2, type=int,
                   help="Pre-scaling factor used during preprocessing. Default: 2")
    return p               

def cli(args: argparse.Namespace) -> int:
    run_SAM(
        test_dir=args.test_dir,
        pred_path=args.pred_path,
        pretrained_model=args.pretrained_model,
        flow_threshold=float(args.flow_threshold),
        scale_factor=int(args.scale_factor),
        cellprob_threshold=float(args.cellprob_threshold)
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)


if __name__ == "__main__":
    raise SystemExit(main())



