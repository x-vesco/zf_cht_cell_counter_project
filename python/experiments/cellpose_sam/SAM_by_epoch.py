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
from typing import Union, Sequence, Optional, List
import argparse

## torch for interpolation
import torch.nn.functional as F
import torch

## to get correct patches
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', '..', '..', 'zf_cht_cell_counter', 'src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.utils.foundational_model_utils import label_data_extract_patch

## area code of Ohio State
random.seed(43210)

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


def train_cellpose_SAM(
    parent_dir: Union[str, Path],
    model_save_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    parent_sub_name: Optional[str] = None,
    max_epochs: int = 200, 
    epoch_interval: int = 10,
    flow_thresholds: Sequence[float] = (0.4, 0.7, 1.0),
    cellprob_thresholds: Sequence[float] = (-1.0, -0.5, 0.0),
    learning_rates: Sequence[float] = (5e-5,),
    weight_decay: float = 0.01,
    final_hw: Optional[int] = None,
    scale_factor: Optional[float] = None,
    as_gray: bool = False,
    starting_model: str = "cpsam",
    ) -> str:
    """
    Train Cellpose-SAM inference on a train dataset.

    Args:
        parent_dir: Directory with training images.
            includes:
                path/name.png --actual image
                path/name_seg.npy --instance segmenation
                path/name_mask.png --CHT mask
        model_save_path: Directory to save model .pth
        output_path: Directory to save output .csv
        parent_sub_name: string for subdirectory that contains /train, /test, /validation
        n_epochs: list for epochs trained to 
        cellprob_thresholds: List for Cellpose's cell probablity threshold
        flow_threshold: List for Cellpose's flow value threshold for bg/foreground
        learning_rates: List for learning rate
        weight_decay: Weight decay (default 0.01)
        final_hw: Image scaling dimension for inference with Cellpose.
        as_gray: convert images to grayscale for training
    Return:
        CSV Path: to instance segmenation read-outs for each model
    """
    ## list of dfs for results
    results = []
    
    if final_hw is None and scale_factor is None:
      raise ValueError("Either final_hw or scale_factor must be defined")
    
    ## actual epochs range 
    epochs = range(epoch_interval, (max_epochs+1), epoch_interval)

    ## getting date and time 
    full_stamp = datetime.datetime.now()
    mdy = full_stamp.strftime("%m%d%y")

    root_dir = Path(parent_dir).expanduser().resolve()
    assert root_dir.exists(), f"Directory: {parent_dir} does not exist"
    if parent_sub_name:
        root_dir = root_dir / str(parent_sub_name)
        assert root_dir.exists(), f"Chosen sub-directory: {parent_dir} does not exist"
    train_dir = str(root_dir /  "train")
    test_dir = str(root_dir / "test")
    val_dir =str(root_dir / "validation")
    for p in (train_dir, test_dir, val_dir):
        assert Path(p).is_dir(), f"Missing subdirectory: {p}"


    model_save_path = Path(model_save_path).expanduser().resolve()
    model_save_path.mkdir(parents=True, exist_ok=True)
    output_path = Path(output_path).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    output_csv = output_path / f"{starting_model}_{mdy}_loop_results.csv"

    tr_roots, tr_data, tr_labels, tr_mask_data = label_data_extract_patch(train_dir, final_hw = final_hw, as_gray = as_gray, scale_factor=scale_factor)
    test_roots, test_data, test_labels, test_mask_data = label_data_extract_patch(test_dir, final_hw = final_hw, as_gray = as_gray, scale_factor=scale_factor)
    val_roots, val_data, val_labels, val_mask_data = label_data_extract_patch(val_dir, final_hw = final_hw, as_gray = as_gray, scale_factor=scale_factor)
    
    for learning_rate in learning_rates:
        for flow_threshold in flow_thresholds:
            for cellprob_threshold in cellprob_thresholds:
                         
                ## early stopping 
                patience = 2
                min_delta = 0.001
                best_score = 0.0
                bad = 0
                best_epoch = 0
              
                ## how to load initally 
                new_model_path = starting_model
              
                print(f"Training with LR = {learning_rate}, Flow Th={flow_threshold}, Cellprob Th={cellprob_threshold}")
              
                # start logger (to see training across epochs)
                logger = io.logger_setup()
              
                for epoch in epochs:
                    
                    epoc_spec_name = f"{parent_dir}_{starting_model}_{mdy}_lr{learning_rate}_ft{flow_threshold}_ct{cellprob_threshold}_ep{epoch}"
              
                    # reload weights to be sure eval uses trained checkpoint
                    try:
                        model = models.CellposeModel(gpu=True, pretrained_model=new_model_path)
                    except TypeError:
                        # older fallback: create model and try to load net weights directly
                        model = models.CellposeModel(gpu=True)
                        try:
                            model.net.load_model(new_model_path)
                        except Exception:
                            pass
              
                    new_model_path, train_losses, test_losses = train.train_seg(
                        model.net,
                        train_data=tr_data,
                        train_labels=tr_labels,
                        train_files=tr_roots,
                        # test_data=val_data,
                        # test_labels=val_labels,
                        # test_files=val_roots,
                        batch_size=4,
                        n_epochs=epoch_interval,
                        learning_rate=learning_rate,
                        weight_decay=weight_decay,
                        save_path=str(model_save_path),
                        model_name=epoc_spec_name
                    )
                   
                    model = models.CellposeModel(gpu=True, pretrained_model=new_model_path)
                                                           
                    test_pred_masks, test_flows, test_styles = model.eval(  # Evaluate on test data
                        test_data,
                        min_size = 3,
                        flow_threshold=flow_threshold,
                        cellprob_threshold=cellprob_threshold
                    )
                  
                    ## needs to be global variable for subsequent for loop
                    thresholds = [0.25, 0.5, 0.75]
                  
                    ### To take out any predictions outside of CHT masks
                    no_cht_test_masks = [
                        pred * (mask > 0)
                        for pred, mask in zip(test_pred_masks, test_mask_data)
                    ]
                  
                    prec_results = flatten_average_precision(test_labels, no_cht_test_masks, thresholds = thresholds)
            
                    result_dict = {
                        'training_directory': os.path.basename(parent_dir),
                        'train_images': tr_roots,
                        'test_images': test_roots,
                        'val_images': val_roots,
                        'starting_model': starting_model,
                        'train_loss': train_losses[-1],
                        'learning_rate': learning_rate,
                        'flow_threshold': flow_threshold,
                        'cellprob_threshold': cellprob_threshold,
                        'epoch': epoch,
                        'final_hw': final_hw, 
                        'scale_factor': scale_factor
                    }
                  
                    # metrics per threshold
                    for th in thresholds:
                        result_dict[f'ap_{th}'] = prec_results.get(f"ap_{th}", None)
                        result_dict[f'tp_{th}'] = prec_results.get(f"tp_{th}", None)
                        result_dict[f'fp_{th}'] = prec_results.get(f"fp_{th}", None)
                        result_dict[f'fn_{th}'] = prec_results.get(f"fn_{th}", None)
                        result_dict[f'recall_{th}'] = prec_results.get(f"recall_{th}", None)
                        result_dict[f'f1_score_{th}'] = prec_results.get(f"f1_score_{th}", None)
                  
                    results.append(result_dict)
                    ap_5 = float(prec_results.get("ap_0.5", 0.0))
                    print(f"Epoch {epoch}: Test AP at IOU 0.5 = {ap_5}")
            
                    improved = (ap_5 - best_score) > min_delta
                    if improved:
                        best_score = ap_5
                        bad = 0
                        best_epoch = epoch
                    else:
                        bad += 1
                        if bad >= patience:
                            print(f"Early stop at epoch chunk={epoch}; best AP@0.5={best_score:.4f} at epoch={best_epoch}")
                            break  # stop iterating epochs for this combo
            
    # Convert results to a DataFrame
    results_df = pd.DataFrame(results)
            
    # Save results to a CSV file
    results_df.to_csv(output_csv, index=False)
    
    return output_csv


def cli_builder() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train_cellpose_SAM",
        description="Train Cellpose-SAM over sweeps of epochs, thresholds, and learning rates.")
    p.add_argument("--parent_dir", required=True, type=Path,
                   help="Root dataset directory (or directory containing the subdir with /train,/test,/validation).")
    p.add_argument("--model_save_path", required=True, type=Path,
                   help="Directory to save model checkpoints (.pth).")
    p.add_argument("--output_path", required=True, type=Path,
                   help="Directory to write CSV results.")
    # optional configuration
    p.add_argument("--parent_sub_name", type=str, default=None,
                   help="Subdirectory under parent-dir that contains /train, /test, /validation.")
    # lists of hyperparameters
    p.add_argument("--flow_thresholds", nargs="+", type=float,
                   default=[0.4, 0.7, 1.0],
                   help="Flow thresholds to try.")
    p.add_argument("--cellprob_thresholds", nargs="+", type=float,
                   default=[-1.0, -0.5, 0.0],
                   help="Cell probability thresholds to try.")
    p.add_argument("--learning_rates", nargs="+", type=float,
                   default=[5e-5],
                   help="Learning rates to try (scientific notation ok).")
    p.add_argument('--max_epochs', type=int, default=500,
                        help='max # of epochs allowed in training')
    p.add_argument('--epoch_interval', type=int, default=10,
                        help='# of epochs between instance segmentation metrics analysis')
    # scalers + flags for image proccessing
    p.add_argument("--weight_decay", type=float, default=0.1,
                   help="Weight decay -- this is default from Cellpose docs.")
    p.add_argument("--final_hw", type=int, default=None,
                   help="Images scaled to this size for cellpose-sam")
    p.add_argument("--final_hw", type=float, default=None,
                   help="Images scaled by this factor for cellpose-sam")
    p.add_argument("--as_gray", action="store_true", default=False,
                   help="Convert images to grayscale for training.")
    p.add_argument("--starting_model", type=str, default="cpsam",
                   help='Starting model alias/checkpoint name (default: "cpsam").')

    return p

def main(argv: List[str] | None = None) -> str:
    parser = cli_builder()
    args = parser.parse_args(argv)
    
    ## calling function
    csv_path = train_cellpose_SAM(
        parent_dir=args.parent_dir,
        model_save_path=args.model_save_path,
        output_path=args.output_path,
        parent_sub_name=args.parent_sub_name,
        max_epochs=args.max_epochs,
        epoch_interval=args.epoch_interval,
        flow_thresholds=args.flow_thresholds,
        cellprob_thresholds=args.cellprob_thresholds,
        learning_rates=args.learning_rates,
        weight_decay=args.weight_decay,
        final_hw=args.final_hw,
        as_gray=args.as_gray,
        starting_model=args.starting_model,
    )
    print(csv_path)
    return str(csv_path)

if __name__ == "__main__":
    main()
