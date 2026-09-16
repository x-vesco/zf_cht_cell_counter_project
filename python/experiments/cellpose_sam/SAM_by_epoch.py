## Purpose: To find which parameters described in cellpose are most suitable to create cellpose model of **high-res** data
## these images are much larger -- dim = 5076Wx2467H (pixels)
## importing necessary packages 

## chosen hyperparam 
MINSIZE_FRAC_AREA = 0.40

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

import torch

## area code of Ohio State
random.seed(43210)

from cellpose_utils import calculate_overall_accuracy, flatten_average_precision
current_dir = os.path.dirname(__file__)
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
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.utils.measure_compute import (
  TrainingMetricsTracker,
  count_trainable_parameters,
  directory_size_bytes,
)


def clear_cuda_memory() -> None:
    """Release Python and CUDA cached memory for long-running sweeps."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def load_best_model(pretrained_model_path: Union[str, Path]):
    try:
        return models.CellposeModel(gpu=True, pretrained_model=str(pretrained_model_path))
    except TypeError:
        model = models.CellposeModel(gpu=True)
        try:
            model.net.load_model(str(pretrained_model_path))
        except Exception:
            pass
        return model

def load_split(root_dir: Path,
               split: str,
               rgb_to_grey: str,
               final_hw: Optional[int],
               scale_factor: Optional[float],
               *,
               use_cht: bool = True,
               crop_to_cht_bbox: bool = False,
               cht_bbox_halo: int = 5,               
               max_samples: Optional[int] = None,
               remove_empty: bool = True,
               ):
    build_dir_output = build_dir_lists(
        test_dir=root_dir / split,
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        model_family="cellpose_sam",        
        axis="HWC",
        squeeze_img=True,
        return_cht_seg=use_cht,
        remove_empty=remove_empty,
        crop_to_cht_bbox_flag=crop_to_cht_bbox,
        cht_bbox_halo=cht_bbox_halo,
    )
    
    if use_cht:
        data, labels, mask_data, roots, og_hws = build_dir_output
    else:
        data, labels, roots, og_hws = build_dir_output
        mask_data = None
        
    if max_samples is not None:
        max_samples = max(1, int(max_samples))
        data = data[:max_samples]
        labels = labels[:max_samples]
        roots = roots[:max_samples]
        og_hws = og_hws[:max_samples]
        if mask_data is not None:
            mask_data = mask_data[:max_samples]
    return data, labels, mask_data, roots, og_hws

def iter_split_samples(root_dir: Path,
                       split: str,
                       rgb_to_grey: str,
                       final_hw: Optional[int],
                       scale_factor: Optional[float],
                       *,
                       remove_empty: bool = False,
                       use_cht: bool = True,
                       crop_to_cht_bbox: bool = False,
                       cht_bbox_halo: int = 5,                       
                       max_samples: Optional[int] = None,
                       lazy_eval: bool = True
                       ):
    sample_iter = build_dir_lists(
        test_dir=root_dir / split,
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        remove_empty=remove_empty,
        model_family="cellpose_sam",
        axis="HWC",
        squeeze_img=True,
        lazy=lazy_eval,
        return_cht_seg=use_cht,
        return_img_paths=True,
        return_og_hw=True,
        crop_to_cht_bbox_flag=crop_to_cht_bbox,
        cht_bbox_halo=cht_bbox_halo,        
    )

    iterable = sample_iter if lazy_eval else zip(*sample_iter)
    for idx, sample in enumerate(iterable):
        if max_samples is not None and idx >= max_samples:
            break
        if use_cht:
            img, seg, cht, path, og_hw = sample
        else:
            img, seg, path, og_hw = sample
            cht = None
            if cht is not None:
                cht = np.asarray(cht > 0, dtype=np.uint8)
        yield img, seg, cht, path, tuple(og_hw)

def iter_cellpose_preds(model,
                        data,
                        cht_masks,
                        flow_threshold: float,
                        cellprob_threshold: float,
                        min_size: int,
                        clear_every: int = 10,
                        pred_dtype=np.int16):
    for idx, img in enumerate(data):
        pred, _, _ = model.eval(
            img,
            min_size=min_size,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
        )
        pred = np.asarray(pred, dtype=pred_dtype)
        if cht_masks is not None:
            mask_bin = np.asarray(cht_masks[idx] > 0, dtype=pred_dtype)
            pred = pred * mask_bin
        yield pred
        if idx % clear_every == 0:
            clear_cuda_memory()

def predict_cellpose_split(model,
                           data,
                           cht_masks,
                           flow_threshold: float,
                           cellprob_threshold: float,
                           min_size: int,
                           clear_every: int = 10):
    return list(
        iter_cellpose_preds(
            model=model,
            data=data,
            cht_masks=cht_masks,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            min_size=min_size,
            clear_every=clear_every,
            pred_dtype=np.int16,
        )            
    )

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
    learning_rates: Sequence[float] = (1e-5,),
    weight_decay: float = 0.01,
    final_hw: Optional[int] = None,
    scale_factor: Optional[float] = None,
    goal_diameter: Optional[float] = None,
    starting_model: str = "cpsam",
    args: Optional[argparse.Namespace] = None,
    use_cht: bool = True,
    crop_to_cht_bbox: bool = False,
    cht_bbox_halo: int = 5,    
    val_save_dir: Optional[Union[str, Path]] = None,
    geom_config: Optional[Union[str, Path]] = None,
    eager_test_load: bool = False,
    max_test_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    lazy_eval: bool = True,
    ) -> str:
    """
    Train Cellpose-SAM inference on a train dataset.
    """
    preprocess_start = time.perf_counter()
    results = []

    epochs = range(epoch_interval, (max_epochs+1), epoch_interval)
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
        scale_factor, med_cell_area, ninety_five_perc_area = find_diameter_aware_scale_factor(
            input_dir=root_dir / "train",
            goal_diameter=goal_diameter,
        )
    else:
        med_cell_area = 9
        ninety_five_perc_area = 18

    tr_data, tr_labels, tr_mask_data, tr_roots, tr_og_hws = load_split(
        root_dir=root_dir,
        split="train",
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        remove_empty=True,      
        use_cht=use_cht,        
        crop_to_cht_bbox=crop_to_cht_bbox,
        cht_bbox_halo=cht_bbox_halo,        
    )
    ## unused
    del tr_mask_data, tr_og_hws
    gc.collect()
    
    train_manifest = make_manifest(
        "train",
        raw_paths=tr_roots,
        label_paths=[],
        example_raw_shape=tr_data[0].shape if len(tr_data) else None,
        example_label_shape=tr_labels[0].shape if len(tr_labels) else None,
    )

    ## lazy manifests for test/validation so they don't need to stay resident
    test_seg_paths = sorted((root_dir / "test").glob("*_seg.npy"))
    if max_test_samples is not None:
        test_seg_paths = test_seg_paths[:max_test_samples]
    
    test_manifest = make_manifest(
        "test",
        raw_paths=[str(p) for p in test_seg_paths],
        label_paths=[],
        example_raw_shape=None,
        example_label_shape=None,
        )
    
    if eager_test_load:
        preloaded_test = list(
            iter_split_samples(
                root_dir=root_dir,
                split="test",
                rgb_to_grey=rgb_to_grey,
                remove_empty=True,
                final_hw=final_hw,
                scale_factor=scale_factor,
                use_cht=use_cht,
                crop_to_cht_bbox=crop_to_cht_bbox,
                cht_bbox_halo=cht_bbox_halo,                
                max_samples=max_test_samples,
                lazy_eval=lazy_eval,
            )
        )
    else:
        preloaded_test = None
        clear_cuda_memory()  
        
    val_seg_paths = sorted((root_dir / "validation").glob("*_seg.npy"))
        
    if max_val_samples is not None:
        val_seg_paths = val_seg_paths[:max_val_samples]
    val_manifest = make_manifest(
        "validation",            
        raw_paths=[str(p) for p in val_seg_paths],
        label_paths=[],        
        example_raw_shape=None,
        example_label_shape=None,
    )
    clear_cuda_memory()        

    min_size = max(4, int(round(MINSIZE_FRAC_AREA * float(med_cell_area))))
    preprocess_seconds = time.perf_counter()    

    derived = {
        "img_dir_resolved": str(root_dir),
        "model_dir_resolved": str(model_dir),
        "output_dir_resolved": str(output_dir),
        "rgb_to_grey": rgb_to_grey,
        "final_hw": final_hw,
        "scale_factor": scale_factor,
        "crop_to_cht_bbox": bool(crop_to_cht_bbox),
        "cht_bbox_halo": int(cht_bbox_halo),        
        "goal_diameter": goal_diameter,
        "starting_model": starting_model,
        "med_cell_area": med_cell_area,
        "min_size": min_size, 
    }

    for learning_rate in learning_rates:
        for flow_threshold in flow_thresholds:
            for cellprob_threshold in cellprob_thresholds:

                min_delta = 0.001
                best_score = 0.0
                non_improve = 0
                best_epoch = 0
                temperance = ceil(f_one_nonimprove / epoch_interval)

                new_model_path = starting_model

                print(f"Training with LR = {learning_rate}, Flow Th={flow_threshold}, Cellprob Th={cellprob_threshold}")

                sub_dir_name = f"{starting_model}_{mdy}_lr{learning_rate}_ft{flow_threshold}_ct{cellprob_threshold}"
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
                early_stopped = False

                for epoch in epochs:
                    tracker.start_epoch(epoch, epoch_span=epoch_interval)

                    model = load_best_model(new_model_path)

                    train_step_start = time.perf_counter()              
                    new_model_path, train_losses, test_losses = train.train_seg(
                        model.net,
                        train_data=tr_data,
                        train_labels=tr_labels,
                        train_files=tr_roots,
                        batch_size=batch_size,
                        n_epochs=epoch_interval,
                        learning_rate=learning_rate,
                        weight_decay=weight_decay,
                        save_path=str(save_dir),
                        model_name="latest.ph"
                    )
                    tracker.record_step(step_start=train_step_start, samples_in_batch=max(len(tr_data), 1))    

                    del model
                    clear_cuda_memory()
                    model = load_best_model(new_model_path)

                    if preloaded_test is not None:
                        test_sample_iter = (
                            (img, seg, cht, path, og_hw)
                            for img, seg, cht, path, og_hw in preloaded_test
                        )
                    else:  ## lazy-load test only when needed
                        test_sample_iter = iter_split_samples(
                            root_dir=root_dir,
                            split="test",
                            remove_empty=False,
                            rgb_to_grey=rgb_to_grey,
                            final_hw=final_hw,
                            scale_factor=scale_factor,
                            use_cht=use_cht,
                            max_samples=max_test_samples,
                            lazy_eval=lazy_eval,
                        )

                    thresholds = [0.25, 0.5, 0.75]

                    tp_sum = np.zeros(len(thresholds), dtype=np.float64)
                    fp_sum = np.zeros(len(thresholds), dtype=np.float64)
                    fn_sum = np.zeros(len(thresholds), dtype=np.float64)
                    n_test = 0
                    for idx, (img, seg, cht, _path, _og_hw) in enumerate(test_sample_iter):
                        pred, _, _ = model.eval(
                            img,
                            min_size=3,
                            flow_threshold=flow_threshold,
                            cellprob_threshold=cellprob_threshold,
                        )
                        pred = np.asarray(pred, dtype=np.int16)
                        if use_cht and cht is not None:
                            pred = pred * np.asarray(cht > 0, dtype=np.int16)

                        _, tp, fp, fn = metrics.average_precision([seg], [pred], thresholds)
                        tp_sum += tp.reshape(-1)
                        fp_sum += fp.reshape(-1)
                        fn_sum += fn.reshape(-1)
                        n_test += 1
                        del pred
                        if idx % 10 == 0:
                            clear_cuda_memory()

                    tp_mean = tp_sum / max(n_test, 1)
                    fp_mean = fp_sum / max(n_test, 1)
                    fn_mean = fn_sum / max(n_test, 1)
                    prec_results = {}
                    for i, th in enumerate(thresholds):
                        precision = tp_mean[i] / (tp_mean[i] + fp_mean[i]) if (tp_mean[i] + fp_mean[i]) > 0 else 0.0
                        recall = tp_mean[i] / (tp_mean[i] + fn_mean[i]) if (tp_mean[i] + fn_mean[i]) > 0 else 0.0
                        f1_score = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
                        prec_results[f"tp_{th}"] = tp_mean[i]
                        prec_results[f"fp_{th}"] = fp_mean[i]
                        prec_results[f"fn_{th}"] = fn_mean[i]
                        prec_results[f"ap_{th}"] = precision
                        prec_results[f"recall_{th}"] = recall
                        prec_results[f"f1_score_{th}"] = f1_score

                    result_dict = {
                        'training_directory': os.path.basename(str(img_dir)),
                        'n_train': len(tr_roots),
                        'n_test': n_test,
                        'n_val': len(val_manifest["raw_paths"]) if isinstance(val_manifest, dict) and "raw_paths" in val_manifest else None,
                        'starting_model': starting_model,
                        'train_loss': train_losses[-1],
                        'learning_rate': learning_rate,
                        'flow_threshold': flow_threshold,
                        'cellprob_threshold': cellprob_threshold,
                        'epoch': epoch,
                        'final_hw': final_hw, 
                        'scale_factor': scale_factor
                    }

                    for th in thresholds:
                        result_dict[f'ap_{th}'] = prec_results.get(f"ap_{th}", None)
                        result_dict[f'tp_{th}'] = prec_results.get(f"tp_{th}", None)
                        result_dict[f'fp_{th}'] = prec_results.get(f"fp_{th}", None)
                        result_dict[f'fn_{th}'] = prec_results.get(f"fn_{th}", None)
                        result_dict[f'recall_{th}'] = prec_results.get(f"recall_{th}", None)
                        result_dict[f'f1_score_{th}'] = prec_results.get(f"f1_score_{th}", None)

                    results.append(result_dict)
                    f1_score_05 = float(prec_results.get("f1_score_0.5", 0.0))
                    tracker.end_epoch()
                    print(f"Epoch {epoch}: Test F1 at IOU 0.5 = {f1_score_05}")

                    clear_cuda_memory()

                    improved = (f1_score_05 - best_score) > min_delta
                    if improved:
                        best_score = f1_score_05
                        non_improve = 0
                        best_epoch = epoch
                        tracker.maybe_mark_best(monitored_metric_value=float(f1_score_05), maximize=True)
                        src = Path(new_model_path)
                        if not src.exists():
                            src = save_dir / "latest.ph"
                        if src.exists():
                            best_model_path.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src, best_model_path)
                        else:
                            print(f"WARNING: could not find checkpoint to copy as best model (expected {new_model_path} or {save_dir/'latest.ph'})")
                    else:
                        non_improve += 1
                        if non_improve >= temperance:
                            print(f"Early stop at epoch chunk={epoch}; best F1@0.5={best_score:.4f} at epoch={best_epoch}")

                            ## evaluate validation using best checkpoint if available
                            model_for_val = load_best_model(best_model_path if best_model_path.exists() else new_model_path)

                            val_samples = list(
                                iter_split_samples(
                                    root_dir=root_dir,
                                    split="validation",
                                    remove_empty=True,
                                    rgb_to_grey=rgb_to_grey,
                                    final_hw=final_hw,
                                    scale_factor=scale_factor,
                                    use_cht=use_cht,
                                    max_samples=max_val_samples,
                                    lazy_eval=lazy_eval,
                                )
                            )
                            
                            val_data = [s[0] for s in val_samples]
                            val_labels = [s[1] for s in val_samples]
                            val_cht = [s[2] for s in val_samples] if use_cht else None
                            val_roots = [s[3] for s in val_samples]
                            val_og_hws = [s[4] for s in val_samples]
                            

                            val_preds = predict_cellpose_split(
                                model=model_for_val,
                                data=val_data,
                                cht_masks=val_cht,
                                flow_threshold=flow_threshold,
                                cellprob_threshold=cellprob_threshold,
                                min_size=3,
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
                                spec_save_dir = Path(val_save_dir) / sub_dir_name / "validation"
                                spec_save_dir.mkdir(parents=True, exist_ok=True)

                            save_val_preds(
                                preds=val_preds,
                                img_paths=val_roots,
                                og_hws=val_og_hws,
                                save_dir=spec_save_dir,
                                save_overlap=True,
                            )

                            annot_agree_recreate(
                                patch_dir=spec_save_dir,
                                geom_config=geom_config,
                                partition="validation"
                            )

                            del model_for_val, val_preds, val_df, val_data, val_labels, val_roots, val_og_hws, val_samples                         
                            clear_cuda_memory()
                            tracker.finalize(
                                preprocess_seconds=preprocess_seconds,
                                disk_bytes=directory_size_bytes(root_dir),
                                batch_size=batch_size,
                                trainable_params=count_trainable_parameters(model),
                                stop_reason="f1_early_stopping",
                            )
                            early_stopped = True
                            break

                if not early_stopped:
                    tracker.finalize(
                        preprocess_seconds=preprocess_seconds,
                        disk_bytes=directory_size_bytes(root_dir),
                        batch_size=batch_size,
                        trainable_params=count_trainable_parameters(model),
                        stop_reason="max_epochs",
                    )
                derived["learning_rate"] = float(learning_rate) if learning_rate is not None else None
                derived["flow_threshold"] = float(flow_threshold) if flow_threshold is not None else None
                derived["cellprob_threshold"] = float(cellprob_threshold) if cellprob_threshold is not None else None
                derived["sub_dir_name"] = str(sub_dir_name) if sub_dir_name is not None else None

                manifests = {
                    "train": train_manifest,
                    "test": test_manifest,
                    "validation": val_manifest,
                }

                save_run_bundle(
                    out_dir=save_dir, 
                    args=args, 
                    derived=derived, 
                    manifests=manifests, 
                )

                del model
                clear_cuda_memory()

    results_df = pd.DataFrame(results)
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
                   default=[0.4])
    p.add_argument("--cellprob_thresholds", nargs="+", type=float,
                   default=[0.0])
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
    p.add_argument(
        "--crop_to_cht_bbox",
        action="store_true",
        help="Crop raw + labels to the CHT mask bounding box before resize transforms.",
    )
    p.add_argument(
        "--cht_bbox_halo",
        type=int,
        default=5,
        help="Halo (pixels) added on each side of the CHT bounding box crop.",
    )    
    p.add_argument('--val_save_dir', metavar='val_dir', type=str, default=None,
                        help="""Validation Prediction Dir: All validation images in 
                              dir will have .png, _mask.png, _inst.npy, and _seg.npy""")
    p.add_argument('--geom_config', metavar='config', type=str, default=None,
                        help="""Where CHT and patchwise dims to create full-size stitched""")
    p.add_argument(
        "--eager_test_load",
        action="store_true",
        help="Preload test split once in memory and reuse it for per-epoch test evaluation.",
    )
    p.add_argument(
        "--no_lazy_eval",
        action="store_true",
        help="Disable lazy per-sample test/validation loading during evaluation.",
    )
    p.add_argument("--max_test_samples", type=int, default=None,
                   help="Optional cap on number of test samples loaded/evaluated each epoch.")
    p.add_argument("--max_val_samples", type=int, default=None,
                   help="Optional cap on number of validation samples used during early-stop evaluation.")    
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
        crop_to_cht_bbox=args.crop_to_cht_bbox,
        cht_bbox_halo=args.cht_bbox_halo,        
        val_save_dir=args.val_save_dir,
        geom_config=args.geom_config,
        eager_test_load=args.eager_test_load,
        max_test_samples=args.max_test_samples,
        max_val_samples=args.max_val_samples,
        lazy_eval=(not args.no_lazy_eval),        
    )
    print(csv_path)
    return 0

### supports both main function and and python - .py running 
if __name__ == "__main__":
    raise SystemExit(main())
