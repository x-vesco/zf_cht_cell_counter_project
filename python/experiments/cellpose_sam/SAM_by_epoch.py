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
from math import ceil
from datetime import datetime

import pandas as pd
from PIL import Image
from pathlib import Path
from tqdm import trange
from time import gmtime, strftime
import time
import gc 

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

from cellpose_utils import calculate_overall_accuracy, flatten_average_precision

current_dir = os.path.dirname(__file__)
## to get correct patches
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)

from benchmark_comp.benchmark_utils import (
  build_dir_lists,
  make_manifest, 
  save_run_bundle,
  find_diameter_aware_scale_factor,
  save_val_preds,
  annot_agree_recreate
)

## to get same validation calculations
src_path = os.path.abspath(os.path.join(current_dir, '..', '..', 'zf_cht_cell_counter', 'src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.utils.measure_compute import (
  TrainingMetricsTracker,
  count_trainable_parameters,
  directory_size_bytes,
)

## area code of Ohio State
random.seed(43210)

def clear_cuda_memory() -> None:
    """Release Python and CUDA cached memory for long-running sweeps."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        
def train_cellpose_SAM(
    img_dir: Union[str, Path],
    model_dir: Union[str, Path],
    output_dir: Union[str, Path],
    rgb_to_grey: str,
    *,
    parent_sub_name: Optional[str] = None,
    max_epochs: int = 200, 
    epoch_interval: int = 10,
    f_one_nonimprove: int = 50,
    batch_size: int = 4,
    flow_thresholds: Sequence[float] = (0.4, 0.7),
    cellprob_thresholds: Sequence[float] = (-0.5, 0.0),
    learning_rates: Sequence[float] = (5e-5,),
    weight_decay: float = 0.01,
    final_hw: Optional[int] = None,
    scale_factor: Optional[float] = None,
    goal_diameter: Optional[float] = None,
    starting_model: str = "cpsam",
    args: Optional[argparse.Namespace] = None,
    use_cht: bool = True,
    val_save_dir: Optional[Union[str, Path]] = None,
    geom_config: Optional[Union[str, Path]] = None,
) -> str:
    """
    Train Cellpose-SAM inference on a train dataset.

    args:
        img_dir: Directory with training images.
            includes:
                path/name.png --actual image
                path/name_seg.npy --instance segmenation
                path/name_mask.png --CHT mask
        model_dir: Directory to save model .pth
        output_dir: Directory to save output .csv
        rgb_to_grey: (str): Color handling found at src/utils
        parent_sub_name: string for subdirectory that contains /train, /test, /validation
        n_epochs: list for epochs trained to 
        cellprob_thresholds: List for Cellpose's cell probablity threshold
        flow_threshold: List for Cellpose's flow value threshold for bg/foreground
        learning_rates: List for learning rate
        weight_decay: Weight decay (default 0.01)
        final_hw: Image scaling dimension for inference with Cellpose.
    return:
        CSV Path: to instance segmenation read-outs for each model
    """
    ## calculate start time so can compare preproc time -- loading in data obj
    preprocess_start = time.perf_counter()
    ## list of dfs for results
    results = []
    
    ## actual epochs range 
    epochs = range(epoch_interval, (max_epochs+1), epoch_interval)

    ## getting date and time 
    full_stamp = datetime.now()
    mdy = full_stamp.strftime("%m%d%y")

    root_dir = Path(img_dir).expanduser().resolve()
    assert root_dir.exists(), f"Directory: {img_dir} does not exist"
    if parent_sub_name:
        root_dir = root_dir / str(parent_sub_name)
        assert root_dir.exists(), f"Chosen sub-directory: {img_dir} does not exist"
    partition = ["train", "test", "validation"]
    for p in partition:
        assert Path(root_dir / p).is_dir(), f"Missing subdirectory: {p}"

    model_dir = Path(model_dir).expanduser().resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / f"{starting_model}_{mdy}_loop_results.csv"

    if val_save_dir is not None:
        val_save_dir = Path(val_save_dir).expanduser().resolve()
        val_save_dir.mkdir(parents=True, exist_ok=True)

    if final_hw is None and scale_factor is None and isinstance(goal_diameter, float):
        scale_factor = find_diameter_aware_scale_factor(input_dir = root_dir / "train",
                                                        goal_diameter = goal_diameter,
                                                        )
                                                        
    tr_data, tr_labels, tr_mask_data, tr_roots, tr_og_hws = build_dir_lists(
                                                    test_dir= root_dir / "train",
                                                    rgb_to_grey=rgb_to_grey,
                                                    final_hw=final_hw,
                                                    scale_factor=scale_factor,
                                                    axis="HWC",
                                                    squeeze_img=True
                                                    )
    ## chosen hyperparam 
    MINSIZE_FRAC_AREA = 0.4
    ## scalable approach for min_size for valid cells 
    med_cell_area, ninety_five_perc_area = calc_med_cell_p95(mask=tr_labels,
                                                     med_cell_area=None,
                                                     ninety_five_perc_area=None)
    
                                                 
    min_size = max(4, int(round(MINSIZE_FRAC_AREA * float(med_cell_area))))
                                                     
    test_data, test_labels, test_mask_data, test_roots, test_og_hws = build_dir_lists(
                                                        test_dir= root_dir / "test",
                                                        rgb_to_grey=rgb_to_grey,
                                                        final_hw=final_hw,
                                                        scale_factor=scale_factor,
                                                        axis="HWC",
                                                        squeeze_img=True
                                                    )
    val_data, val_labels, val_mask_data, val_roots, val_og_hws = build_dir_lists(
                                                        test_dir= root_dir / "validation",
                                                        rgb_to_grey=rgb_to_grey,
                                                        final_hw=final_hw,
                                                        scale_factor=scale_factor,
                                                        axis="HWC",
                                                        squeeze_img=True
                                                    )
    
    ## flag default to using mask_data
    test_cht = test_mask_data if use_cht else None
    val_cht  = val_mask_data  if use_cht else None                                                    
    preprocess_seconds = time.perf_counter() - preprocess_start    
        
    derived = {
        "img_dir_resolved": str(root_dir),
        "model_dir_resolved": str(model_dir),
        "output_dir_resolved": str(output_dir),
        "rgb_to_grey": rgb_to_grey,
        "final_hw": final_hw,
        "scale_factor": scale_factor,
        "goal_diameter": goal_diameter,
        "starting_model": starting_model,
        "med_cell_area": med_cell_area,
        "min_size": min_size, 
    }
    
    manifests = {
        "train": make_manifest(
            "train",
            raw_paths=tr_roots,
            label_paths=[],
            example_raw_shape=tr_data[0].shape if len(tr_data) else None,
            example_label_shape=tr_labels[0].shape if len(tr_labels) else None,
        ),
        "test": make_manifest(
            "test",
            raw_paths=test_roots,
            label_paths=[],
            example_raw_shape=test_data[0].shape if len(test_data) else None,
            example_label_shape=test_labels[0].shape if len(test_labels) else None,
        ),
        "validation": make_manifest(
            "validation",
            raw_paths=val_roots,
            label_paths=[],
            example_raw_shape=val_data[0].shape if len(val_data) else None,
            example_label_shape=val_labels[0].shape if len(val_labels) else None,
        ),
    }
                                                
    for learning_rate in learning_rates:
        for flow_threshold in flow_thresholds:
            for cellprob_threshold in cellprob_thresholds:
                         
                ## early stopping 
                min_delta = 0.001
                best_score = 0.0
                non_improve = 0
                best_epoch = 0
                ## number of intervals for stopping
                temperance = ceil(f_one_nonimprove / epoch_interval)

                ## how to load initally 
                new_model_path = starting_model
              
                print(f"Training with LR = {learning_rate}, Flow Th={flow_threshold}, Cellprob Th={cellprob_threshold}")
                
                sub_dir_name = f"{starting_model}_{mdy}_lr{learning_rate}_ft{flow_threshold}_ct{cellprob_threshold}"
                ## model-wise directories
                save_dir =  model_dir / sub_dir_name
                save_dir.mkdir(parents=True, exist_ok=True)
                output_save_dir = output_dir / sub_dir_name
                output_save_dir.mkdir(parents=True, exist_ok=True)
                best_model_path = save_dir / "models" / "best.ph"
                
                tracker = TrainingMetricsTracker(
                    output_dir=output_save_dir,
                    run_name=f"cellpose_{sub_dir_name}",
                    patch_size=str(final_hw) if final_hw is not None else None,
                    upscale_factor=scale_factor,
                )
                early_stopped = False ## to track if stop at F1 score convergence
                
                for epoch in epochs:
                    ## for computation
                    tracker.start_epoch(epoch, epoch_span=epoch_interval)
                    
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
                          
                    train_step_start = time.perf_counter()              
                    new_model_path, train_losses, test_losses = train.train_seg(
                        model.net,
                        train_data=tr_data,
                        train_labels=tr_labels,
                        train_files=tr_roots,
                        # test_data=val_data,
                        # test_labels=val_labels,
                        # test_files=val_roots,
                        batch_size=batch_size,
                        n_epochs=epoch_interval,
                        learning_rate=learning_rate,
                        weight_decay=weight_decay,
                        save_path=str(save_dir),
                        model_name="latest.ph"
                    )
                    ## calculate time for this loop 
                    tracker.record_step(step_start=train_step_start, samples_in_batch=max(len(tr_data), 1))    
          
                    ## reload in model to test
                    model = models.CellposeModel(gpu=True, pretrained_model=str(new_model_path))
                    
                    test_pred_masks = []
                    for idx, img in enumerate(test_data):

                        pred, _, _ = model.eval(
                            img,
                            min_size=3,
                            flow_threshold=flow_threshold,
                            cellprob_threshold=cellprob_threshold,
                        )
                        pred = pred.astype(np.int32, copy=False)
                    
                        if test_cht is not None:
                            cht_mask = test_cht[idx]
                            mask_bin = (cht_mask > 0).astype(np.int32)
                        else:
                            mask_bin = None
                    
                        if mask_bin is not None:
                            pred = pred * mask_bin
                        test_pred_masks.append(pred)
                        del pred
                        if idx % 10 == 0:
                            clear_cuda_memory()
                            
                    ## needs to be global variable for subsequent for loop
                    thresholds = [0.25, 0.5, 0.75]
                  
                    ## take out any predictions outside of CHT masks
                    if test_cht is not None:
                        test_pred_masks = [
                            pred * (mask > 0)
                            for pred, mask in zip(test_pred_masks, test_cht)
                        ]

                    prec_results = flatten_average_precision(test_labels, test_pred_masks, thresholds = thresholds)
            
                    del test_pred_masks
                    clear_cuda_memory()
                    
                    result_dict = {
                        'training_directory': os.path.basename(img_dir),
                        'n_train': len(tr_roots),
                        'n_test': len(test_roots),
                        'n_val': len(val_roots),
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
                    tracker.end_epoch() ## last behavior for epoch 
                    ## here including calculation of ap in epoch b/c part of training behavior
                    print(f"Epoch {epoch}: Test AP at IOU 0.5 = {ap_5}")
            
                    improved = (ap_5 - best_score) > min_delta
                    if improved:
                        best_score = ap_5
                        non_improve = 0
                        best_epoch = epoch
                        tracker.maybe_mark_best(monitored_metric_value=float(ap_5), maximize=True)
                        src = Path(new_model_path)
                        if not src.exists():
                            # fallback to the known latest checkpoint name
                            src = save_dir / "latest.ph"
                        if src.exists():
                            shutil.copy2(src, best_model_path)
                        else:
                            print(f"WARNING: could not find checkpoint to copy as best model (expected {new_model_path} or {save_dir/'latest.ph'})")
                    else:
                        non_improve += 1
                        if non_improve >= temperance:
                            print(f"Early stop at epoch chunk={epoch}; best AP@0.5={best_score:.4f} at epoch={best_epoch}")
                            
                            val_preds, _, _ = model.eval( 
                                    val_data,
                                    min_size = min_size,
                                    flow_threshold=flow_threshold,
                                    cellprob_threshold=cellprob_threshold
                                    )
    
                            val_df, _, _ = compare_instance_seg(
                                      y_pred=val_preds,
                                      img=val_data,
                                      mask=val_labels,
                                      image_path=val_roots,
                                      cht_binary=val_cht,
                                      thresholds=np.arange(0.2, 0.95, 0.05).tolist(),
                                      epoch=epoch,
                                      train_test="test",
                                      cellprob_thresholds=None,
                                      med_cell_area=med_cell_area,
                                      ninety_five_perc_area=ninety_five_perc_area,
                                      save_prob_maps=False,
                                      save_fps_dir=None
                                      )
                            val_df.to_csv(output_save_dir / f"validation_results_{mdy}.csv", index=False)
                            
                            spec_save_dir = None
                            if val_save_dir is not None:
                                spec_save_dir = output_save_dir / "validation"
                                spec_save_dir.mkdir(parents=True, exist_ok=True)

                            save_val_preds(
                                preds=val_preds,
                                img_paths=val_roots,
                                og_hws=val_og_hws,
                                save_dir=spec_save_dir,
                                save_overlap=True,
                                )
                                
                            ## will only save if geom_config defined for validation set
                            annot_agree_recreate(
                                patch_dir=spec_save_dir,
                                geom_config=geom_config,
                                partition="validation"
                            )
                            
                            del val_preds, val_df
                            clear_cuda_memory()
                            tracker.finalize(
                                preprocess_seconds=preprocess_seconds,
                                disk_bytes=directory_size_bytes(root_dir),
                                batch_size=batch_size,
                                trainable_params=count_trainable_parameters(model.net),
                                stop_reason="f1_early_stopping",
                            )
                            early_stopped = True
                            break  # stop iterating epochs for this combo

                if not early_stopped:
                    tracker.finalize(
                        preprocess_seconds=preprocess_seconds,
                        disk_bytes=directory_size_bytes(root_dir),
                        batch_size=batch_size,
                        trainable_params=count_trainable_parameters(model.net),
                        stop_reason="max_epochs",
                    )
                derived["learning_rate"] = float(learning_rate) if learning_rate is not None else None
                derived["flow_threshold"] = float(flow_threshold) if flow_threshold is not None else None
                derived["cellprob_threshold"] = float(cellprob_threshold) if cellprob_threshold is not None else None
                derived["sub_dir_name"] = str(sub_dir_name) if sub_dir_name is not None else None

                save_run_bundle(out_dir=save_dir, 
                                args=args, 
                                derived=derived, 
                                manifests=manifests, 
                                )
                                
                del model
                clear_cuda_memory()
    # convert results to a DataFrame
    results_df = pd.DataFrame(results)
            
    # Save results to a CSV file
    results_df.to_csv(output_csv, index=False)

    clear_cuda_memory()
    return output_csv

def cli_builder() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train_cellpose_SAM",
        description="Train Cellpose-SAM over sweeps of epochs, thresholds, and learning rates."
    )
    p.add_argument("--img_dir", required=True, type=Path,
                   help="Root dataset directory (or directory containing the subdir with /train,/test,/validation).")
    p.add_argument("--model_dir", required=True, type=Path,
                   help="Directory to save model checkpoints (.ph).")
    p.add_argument("--output_dir", required=True, type=Path,
                   help="Directory to write CSV results.")
    p.add_argument("--starting_model", type=str, default="cpsam",
                   help='Starting model alias/checkpoint name (default: "cpsam").')
    p.add_argument("--parent_sub_name", type=str, default=None,
                   help="Subdirectory under img_dir that contains /train, /test, /validation.")
    p.add_argument("--flow_thresholds", nargs="+", type=float,
                   default=[0.4, 0.7, 1.0])
    p.add_argument("--cellprob_thresholds", nargs="+", type=float,
                   default=[-1.0, -0.5, 0.0])
    p.add_argument("--learning_rates", nargs="+", type=float,
                   default=[5e-5])
    p.add_argument("--max_epochs", type=int, default=500)
    p.add_argument("--epoch_interval", type=int, default=10)
    p.add_argument("--f_one_nonimprove", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=4,
                   help="Batch size used for training batches.")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument(
        "--rgb_to_grey",
        choices=["rgb", "none", "stdgreyconv", "auto", "pick_red", "pick_green", "pick_blue"],
        default="pick_red",
    )
    p.add_argument("--final_hw", type=int, default=None,
                   help="Resize/crop target H=W for training/eval patches.")
    p.add_argument("--scale_factor", type=float, default=None)
    p.add_argument(
        "--goal_diameter",
        type=float,
        default=None,
        help=(
            "Target cell diameter in pixels used to compute an image scale factor. "
            "The script estimates the median cell diameter from segmentation masks "
            "and rescales images so that the median cell diameter matches this value. "
            "Default: None."
        ),
    )    
    p.add_argument(
        "--no_cht",
        action="store_true",
        help="Disable use of CHT binary masks (default is to use CHT)."
    )                        
    p.add_argument('--val_save_dir', metavar='val_dir', type=str, default=None,
                        help="""Validation Prediction Dir: All validation images in 
                              dir will have .png, _mask.png, _inst.npy, and _seg.npy""")
    p.add_argument('--geom_config', metavar='config', type=str, default=None,
                        help="""Where CHT and patchwise dims to create full-size stitched""")
    return p

def main(argv: List[str] | None = None) -> str:
    args = cli_builder().parse_args(argv)

    use_cht = not args.no_cht
    
    csv_path = train_cellpose_SAM(
        img_dir=args.img_dir,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        rgb_to_grey=args.rgb_to_grey,
        parent_sub_name=args.parent_sub_name,
        max_epochs=args.max_epochs,
        epoch_interval=args.epoch_interval,
        f_one_nonimprove=args.f_one_nonimprove,
        batch_size=args.batch_size,
        flow_thresholds=args.flow_thresholds,
        cellprob_thresholds=args.cellprob_thresholds,
        learning_rates=args.learning_rates,
        weight_decay=args.weight_decay,
        final_hw=args.final_hw,
        scale_factor=args.scale_factor,
        goal_diameter=args.goal_diameter,
        starting_model=args.starting_model,
        args=args,
        use_cht=use_cht,
        val_save_dir=args.val_save_dir,
        geom_config=args.geom_config,
    )
    print(csv_path)
    return 0


### supports both main function and and python - .py running 
if __name__ == "__main__":
    raise SystemExit(main())


