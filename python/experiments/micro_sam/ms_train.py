## training same combined data on micro-sam finetuned model 
## CONDA ENV -- micro-sam_env --- just ran -- conda install -c conda-forge micro_sam
## source:: https://github.com/computational-cell-analytics/micro-sam/blob/master/notebooks/sam_finetuning.ipynb
import gc
import os
import sys
import json
import argparse
from pathlib import Path
from time import gmtime, strftime
import inspect
import time
from math import ceil
from typing import Any, Iterable, Optional, Tuple, Union, List
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from shutil import copy2
import socket
from datetime import datetime
import matplotlib.pyplot as plt

from torch_em.util.debug import check_loader
from torch_em.data import MinInstanceSampler

import micro_sam.training as sam_training
from micro_sam.automatic_segmentation import get_predictor_and_segmenter, automatic_instance_segmentation

from skimage.segmentation import relabel_sequential

# my project imports
from ms_utils import tile_halo_from_patch, to_ais_format

current_dir = os.path.dirname(__file__)
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)
from benchmark_comp.benchmark_utils import (
  save_tensor_lists,
  RawResizeTransform, 
  LabelResizeTransform,
  build_dir_lists,
  make_manifest, 
  save_run_bundle,
  find_diameter_aware_scale_factor,
  save_val_preds,
  annot_agree_recreate
)
  
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.utils.measure_compute import (
  TrainingMetricsTracker,
  count_trainable_parameters,
  directory_size_bytes,
)

## ----------------------- cleaning cache --------------------------------------
def clear_cuda_memory() -> None:
    """Release Python and CUDA cached memory for long-running sweeps."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def prune_tensorboard_events(root_dir: Path, keep_latest: int = 1) -> None:
    """Keep only the latest TensorBoard event files per run directory.

    Matches files with names like:
      events.out.tfevents.<timestamp>.<host>.<pid>.<counter>
    """
    event_files = list(root_dir.glob("**/events.out.tfevents.*"))
    grouped: dict[Path, list[Path]] = {}
    for event_file in event_files:
        grouped.setdefault(event_file.parent, []).append(event_file)

    for _, files_in_dir in grouped.items():
        files_in_dir.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for stale_file in files_in_dir[keep_latest:]:
            stale_file.unlink(missing_ok=True)  
            
## -----------------------instance segmentation function------------------------
def inst_seg_dir_wise(img_dir: Union[str, Path],
                      model_dir: Union[str, Path],
                      output_dir: Union[str, Path],
                      rgb_to_grey: str,
                      final_hw: Optional[int],
                      scale_factor: Optional[float],
                      patch_shape: tuple,
                      checkpoint_name: str,
                      med_cell_area: float,
                      ninety_five_perc_area: float,
                      partition: str = "test",
                      use_cht: bool = True, 
                      val_save_dir: Optional[Union[str, Path]] = None,
                      geom_config: Optional[Union[str, Path]] = None,
                      epoch: int = 0,
                      model_type: str = "vit_b_lm",
                      device: str = "cuda",
                      lazy_eval: bool = True,
                      preloaded_samples: Optional[list] = None,
                      ):

    mdy = strftime("%m%d%Y", gmtime())
    inst_dfs = []

    if partition == "test":
        thresholds = [0.25, 0.50, 0.75]
        checkpoint_path = str(model_dir / "checkpoints" / checkpoint_name / "latest.pt") 
    elif partition == "validation":
        thresholds = np.arange(0.2, 0.95, 0.05).tolist()
        checkpoint_path = str(model_dir / "checkpoints" / checkpoint_name / "best.pt") 
    else:
        raise ValueError(f"partition: {partition} must be test or validation")

    inst_path = output_dir / f"microsam_validation_{mdy}_inst_metrics.csv"
                        
    if preloaded_samples is not None:
        iterable = (
            (img, seg, cht, path, tuple(og_hw))
            for img, seg, cht, path, og_hw in preloaded_samples
        )
    else:
        sample_iter = build_dir_lists(
            test_dir=img_dir / partition,
            rgb_to_grey=rgb_to_grey,
            final_hw=final_hw,
            scale_factor=scale_factor,
            remove_empty=(partition != "validation"),            
            model_family="micro_sam",
            axis="HWC",
            squeeze_img=True,
            lazy=lazy_eval,
        )

        if lazy_eval:
            iterable = sample_iter
        else:
            iterable = zip(*sample_iter)
            
    tile_shape, halo = tile_halo_from_patch(patch_shape)

    predictor, segmenter = get_predictor_and_segmenter(
        model_type=model_type,
        checkpoint=str(checkpoint_path),
        device=device,
        is_tiled=(tile_shape is not None),
        )
  
    for img, seg, cht, path, og_hw in iterable:
      
        ## if False, then do not use -- turned to None
        cht_now  = cht if use_cht else None    
        
        pred = automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            input_path=to_ais_format(img),
            ndim=2,
            tile_shape=tile_shape,
            halo=halo
        )
        inst_df_single, _, _ = compare_instance_seg(
            y_pred=pred,
            img=img,
            mask=seg,
            image_path=path,
            cht_binary=cht_now,
            thresholds=thresholds,
            epoch=epoch,
            train_test=partition,
            cellprob_thresholds=None,
            med_cell_area=med_cell_area,
            ninety_five_perc_area=ninety_five_perc_area,
            save_prob_maps=False,
            save_fps_dir=None
        )
        inst_dfs.append(inst_df_single)
        if partition == "validation":
            save_val_preds(
                preds=[pred],
                img_paths=[path],
                og_hws=[og_hw],
                save_dir=val_save_dir,
                save_overlap=True,
                )
        del pred, inst_df_single
        gc.collect()
        clear_cuda_memory()
        
    inst_df = pd.concat(inst_dfs, axis=0)
    if partition == "validation":
        inst_df.to_csv(inst_path, index=False)
        annot_agree_recreate(
            patch_dir=val_save_dir,
            geom_config=geom_config,
            partition="validation",
        )
 
    del inst_dfs, predictor, segmenter
    clear_cuda_memory()
    return inst_df

##---------------------------micro-sam epoch loop ------------------------------
def microsam_epoch_loop(img_dir: str,
                        model_dir: str,
                        output_dir: str,
                        train_loader,
                        test_loader,
                        rgb_to_grey: str,
                        patch_shape: tuple,
                        final_hw: Optional[int] = None,
                        scale_factor: Optional[float] = None,
                        goal_diameter: Optional[float] = None,
                        checkpoint_name: str = "ckpt",
                        model_type: str = "vit_b_lm",
                        n_objects_per_batch: Optional[int] = 5,
                        max_epochs: int = 500,
                        epoch_interval: int = 10,
                        f_one_nonimprove: int = 50,
                        tolerance: float = 1e-12,
                        train_instance_segmentation: bool = True, 
                        use_cht: bool = True,
                        prune_tb_events: bool = False,
                        val_save_dir: Optional[Union[str, Path]] = None,
                        geom_config: Optional[Union[str, Path]] = None,                        
                        batch_size: Optional[int] = None,
                        med_cell_area: float = 9,
                        ninety_five_perc_area: float = 18,
                        lazy_eval: bool = True,
                        eager_test_load: bool = False,
                        ):
    '''
    args:
      model_dir: directory for checkpoints
      output_dir: directory for saving CSV metric outputs
      train_loader: training dataset loader
      test_loader: test dataset loader
      checkpoint_name: name for checkpoint subfolder
      model_type: SAM backbone variant
      n_objects_per_batch: number of masks sampled per training batch
      max_epochs: total epochs before forced stop
      epoch_interval: number of epochs between metric checks
      f_one_nonimprove: patience for early stopping (in epochs)
      tolerance: minimal F1 improvement needed to reset patience
    returns:
      model: returns stardist model so do not have to reload for validation images
      comb_df (pd array): instance segmentation dataframe
    '''    
    preprocess_start = time.perf_counter()    
    ## need date 
    mdy = strftime("%m%d%Y", gmtime()) 
    ## actual intervals of our epochs                      
    epochs = range(epoch_interval, (max_epochs+1), epoch_interval)
    model_dir = Path(model_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)    
    test_path = output_dir / f"test_start_{model_type}_{mdy}_ap_metrics.csv"
    val_path = output_dir / f"val_start_{model_type}_{mdy}_ap_metrics.csv"
    max_f1 = float(0)
    ## number of intervals for stopping
    temperance = ceil(f_one_nonimprove / epoch_interval)
    non_improve = int(0) ## counter for non improvement at epoch intervals
    inst_dfs = [] ## collecting all interval instance seg 
    ckpt_dir = model_dir / "checkpoints" / checkpoint_name
    latest_weights = ckpt_dir / "latest.pt"
    best_weights   = ckpt_dir / "best.pt"

    ## declaring device 
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training
                                                
    preprocess_seconds = time.perf_counter() - preprocess_start

    tracker = TrainingMetricsTracker(
        output_dir=output_dir,
        run_name=f"micro_sam_{checkpoint_name}_{mdy}",
        patch_size=str(patch_shape),
        upscale_factor=scale_factor,
    )
    
    trainable_params = None
    if hasattr(sam_training, "get_trainable_sam_model"):
        try:
            trainable_model = sam_training.get_trainable_sam_model(model_type=model_type, device=device)
            trainable_params = count_trainable_parameters(trainable_model)
            del trainable_model
            clear_cuda_memory()
        except Exception:
            trainable_params = None

    preloaded_test_samples = None
    if eager_test_load:
        te_data_full, te_seg_full, te_cht_full, te_paths_full, te_og_hws_full = build_dir_lists(
            test_dir=Path(img_dir) / "test",
            rgb_to_grey=rgb_to_grey,
            final_hw=final_hw,
            scale_factor=scale_factor,
            model_family="micro_sam",            
            axis="HWC",
            squeeze_img=True,
            lazy=False,
            return_cht_seg=True,
            return_img_paths=True,
            return_og_hw=True,
        )
        preloaded_test_samples = list(zip(te_data_full, te_seg_full, te_cht_full, te_paths_full, te_og_hws_full))

    ## iterate through each needed epoch
    for ep in epochs:
        ## start compute tracking
        tracker.start_epoch(ep, epoch_span=epoch_interval)
        if ep == epoch_interval:
            chpt_pth = None
        else:
            chpt_pth = str(model_dir / "checkpoints" / checkpoint_name / "latest.pt")

        ## run training
        train_step_start = time.perf_counter()        
        train_sam_kwargs = {
            "name": checkpoint_name,
            "save_root": model_dir,
            "model_type": model_type,
            "train_loader": train_loader,
            "val_loader": test_loader,
            "n_epochs": epoch_interval,
            "checkpoint_path": chpt_pth,
            "n_objects_per_batch": n_objects_per_batch,
            "with_segmentation_decoder": train_instance_segmentation,
            "device": device,
        }
        if "overwrite_training" in inspect.signature(sam_training.train_sam).parameters:
            train_sam_kwargs["overwrite_training"] = False
        sam_training.train_sam(**train_sam_kwargs)
        
        samples_seen = int(len(train_loader) * int(batch_size))
        tracker.record_step(step_start=train_step_start, samples_in_batch=max(samples_seen, 1))        
        
        inst_df = inst_seg_dir_wise(img_dir=img_dir,
                                    model_dir=model_dir,
                                    output_dir=output_dir,
                                    rgb_to_grey=rgb_to_grey,
                                    final_hw=final_hw,
                                    scale_factor=scale_factor,
                                    patch_shape=patch_shape,
                                    checkpoint_name=checkpoint_name,
                                    med_cell_area=med_cell_area,
                                    ninety_five_perc_area=ninety_five_perc_area,
                                    partition="test",
                                    use_cht=use_cht, 
                                    val_save_dir=val_save_dir,
                                    geom_config=geom_config,
                                    epoch=ep,
                                    lazy_eval=lazy_eval,
                                    preloaded_samples=preloaded_test_samples,
                                    )
        clear_cuda_memory()
        if prune_tb_events:
            prune_tensorboard_events(model_dir / "logs" / checkpoint_name, keep_latest=1)
            
        inst_dfs.append(inst_df) ## add in stats from instance seg 
        score_df = inst_df
        if "threshold" in inst_df.columns:
            score_df = inst_df[np.isclose(inst_df["threshold"].astype(float), 0.5)]
            if len(score_df) == 0:
                score_df = inst_df

        tot_tp = score_df["tp"].sum()
        tot_fp = score_df["fp"].sum()
        tot_fn = score_df["fn"].sum()
        del inst_df

        tot_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0
        tot_recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0
        tot_f1 = (2*tot_prec*tot_recall) / (tot_prec+tot_recall) if  (tot_prec+tot_recall) > 0 else 0
        tracker.end_epoch()
        print(f"Epoch {ep}: Test Images - AP = {tot_prec:.3f}, Recall = {tot_recall:.3f}, F1 = {tot_f1:.3f}")
        if tot_f1 > (max_f1 + tolerance):
            non_improve = 0
            max_f1 = tot_f1
            tracker.maybe_mark_best(monitored_metric_value=float(tot_f1), maximize=True)
            if latest_weights.exists():
                copy2(latest_weights, best_weights)
                print(f"New best checkpoint saved: {best_weights}")
        else:
            non_improve += 1
            if non_improve >= temperance:
                print(f"Early stopping at epoch {ep} (F1 = {tot_f1}) (no F1 improvement for {temperance} checks).")
                test_df = pd.concat(inst_dfs, axis = 0)
                test_df.to_csv(test_path)
                val_df  = inst_seg_dir_wise(img_dir=img_dir,
                                            model_dir=model_dir,
                                            output_dir=output_dir,
                                            rgb_to_grey=rgb_to_grey,
                                            final_hw=final_hw,
                                            scale_factor=scale_factor,
                                            patch_shape=patch_shape,
                                            checkpoint_name=checkpoint_name,
                                            med_cell_area=med_cell_area,
                                            ninety_five_perc_area=ninety_five_perc_area,
                                            partition="validation",
                                            use_cht=use_cht, 
                                            val_save_dir=val_save_dir,
                                            geom_config=geom_config,
                                            epoch=ep,
                                            lazy_eval=lazy_eval,
                                            )
                val_df.to_csv(val_path, index=False)                                            
                del val_df
                clear_cuda_memory()
                
                if prune_tb_events:
                    prune_tensorboard_events(model_dir / "logs" / checkpoint_name, keep_latest=1)
                tracker.finalize(
                    preprocess_seconds=preprocess_seconds,
                    disk_bytes=directory_size_bytes(img_dir),
                    batch_size=batch_size,
                    trainable_params=trainable_params,
                    stop_reason="f1_early_stopping",
                )                        
                return ## stop training    
              
    print(f"Full training to epoch {ep} Test :(F1 = {tot_f1})")
    test_df = pd.concat(inst_dfs, axis=0) ## if runs to max epoch
    test_df.to_csv(test_path, index=False)
    val_df  = inst_seg_dir_wise(img_dir=img_dir,
                                  model_dir=model_dir,
                                  output_dir=output_dir,
                                  rgb_to_grey=rgb_to_grey,
                                  final_hw=final_hw,
                                  scale_factor=scale_factor,
                                  patch_shape=patch_shape,
                                  checkpoint_name=checkpoint_name,
                                  med_cell_area=med_cell_area,
                                  ninety_five_perc_area=ninety_five_perc_area,
                                  partition="validation",
                                  use_cht=use_cht, 
                                  val_save_dir=val_save_dir,
                                  geom_config=geom_config,
                                  epoch=ep,
                                  lazy_eval=lazy_eval,
                                  )
    val_df.to_csv(val_path, index=False)    
    del val_df
    clear_cuda_memory()
            
    tracker.finalize(
        preprocess_seconds=preprocess_seconds,
        disk_bytes=directory_size_bytes(img_dir),
        batch_size=batch_size,
        trainable_params=trainable_params,
        stop_reason="max_epochs",
    )
    return ## stop training    

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run a pre-trained model to quantify the number of HSPCs in a given CHT image')
    parser.add_argument('--img_dir', metavar='image_directory', type=str, default=str(Path.cwd()),
                        help='Image directory: All images in this directory will be evaluated')
    parser.add_argument('--model_dir', metavar='mdir', type=str, default=str(Path.cwd() / "models"),
                        help='''Model directory: has two important checkpoint paths:
                                  - model_dir / "checkpoints" / checkpoint_name / "latest.pt"
                                  - model_dir / "checkpoints" / checkpoint_name / "best.pt"
                            ''')
    parser.add_argument('--output_dir', metavar='odir', type=str, default=str(Path.cwd() / "output"),
                        help='Output directory: Where metrics .csv will be saved')
    parser.add_argument('--img_dir_name', metavar='name_new_directory', type=str, default="microsam_imgs",
                        help='''New directory where new images will be copied and follow format:
                                train/image/img_1.png
                                test/cht_mask/img_1_mask.png
                                validation/seg_mask/img_1_seg.tif
                                ''')
    parser.add_argument('--model_type', metavar='starting micro-sam model', type=str, default="vit_b_lm",
                        help='''
                        LM Generalist Models (for Light Microscopy)
                            vit_l_lm             Large Vision Transformer (ViT-L) LM generalist
                            vit_b_lm             Base Vision Transformer (ViT-B) LM generalist
                            vit_t_lm             Tiny Vision Transformer (ViT-T) LM generalist (MobileSAM-based)
                        
                        EM Organelle Models (for Electron Microscopy / Organelle Segmentation)
                            vit_l_em_organelles  Large ViT, EM organelle specialist
                            vit_b_em_organelles  Base ViT, EM organelle specialist
                            vit_t_em_organelles  Tiny ViT, EM organelle specialist (MobileSAM-based)
                        
                        Histopathology Models
                            vit_b_histopathology Base ViT, histopathology specialist
                            vit_l_histopathology Large ViT, histopathology specialist
                            vit_h_histopathology Huge ViT, histopathology specialist
                            ''')
    parser.add_argument('--patch_size', metavar='ps', type=int, default=512, help='Resized patches for micro-sam: def 512 to match micro-sam image size + cell size')
    parser.add_argument('--batch_size', type=int, default=3,
                        help='Batch size used for predictions - Larger batch sizes increase speed but need greater GPU availability')
    parser.add_argument('--f_one_nonimprove', metavar='non_improving_epochs_allowed', type=int, default=50,
                        help='Number of epochs that training loop will run with no improvement in test image loss value')
    parser.add_argument('--n_objects_per_batch', metavar='# of augmentations per training image', type=int, default=5,
                        help='Number of augmented images generated per training full fish image -- default 5')
    parser.add_argument('--max_epochs', type=int, default=500,
                        help='max # of epochs allowed in training')
    parser.add_argument('--epoch_interval', type=int, default=10,
                        help='# of epochs between instance segmentation metrics analysis')
    parser.add_argument('--print_imgs', type=bool, default=False,
                        help='only interactive -- print example of train/test loaders')
    parser.add_argument('--train_instance_segmentation', type=bool, default=True,
                        help='True if looking to complete instance segmentation')
    parser.add_argument(
        '--rgb_to_grey',
        choices=['rgb', 'none','stdgreyconv', 'auto', 'pick_red', 'pick_green', 'pick_blue'],
        default='pick_red',
        help='Color handling: rgb=3ch; stdgreyconv=fixed 0.299/0.587/0.114; default = pick_red -- just run on first channel.'
    )
    parser.add_argument('--final_hw', type=int, default=None)
    parser.add_argument('--scale_factor', type=float, default=None)
    parser.add_argument(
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
    parser.add_argument(
        "--no_cht",
        action="store_true",
        help="Disable use of CHT binary masks (default is to use CHT)."
    )
    parser.add_argument(
        "--disable_tensorboard_images",
        action="store_true",
        help="Disable tensorboard image logging during training to reduce disk usage."
    )
    parser.add_argument(
        "--prune_tensorboard_events",
        action="store_true",
        help="After each training interval, delete old tensorboard event files and keep only the latest one."
    )
    parser.add_argument(
        "--no_lazy_eval",
        action="store_true",
        help="Disable lazy iteration for evaluation splits and preload eval samples in memory per evaluation call.",
    )
    parser.add_argument(
        "--eager_test_load",
        action="store_true",
        help="Preload test split once in memory and reuse it for per-epoch test evaluation.",
    )    
    parser.add_argument('--val_save_dir', metavar='image_directory', type=str, default=None,
                        help="""Validation Prediction Dir: All validation images in 
                              dir will have .png, _mask.png, _inst.npy, and _seg.npy""")
    parser.add_argument('--geom_config', metavar='config', type=str, default=None,
                        help="""Where CHT and patchwise dims to create full-size stitched""")
    return parser

def _load_split_paths(split_dir: Path) -> tuple[list[str], list[str]]:
    """
    Resolve image + cached label paths for a split using exactly the same options
    across train and test loading.
    """
    _, _, img_paths, label_img_paths = save_tensor_lists(
        search_dir=split_dir,
        normalize01=False,
        remove_empty=True,
        return_img_paths=True,
        return_cached_label_paths=True,
        return_og_hw=False,
    )
    if len(img_paths) != len(label_img_paths):
        raise RuntimeError(
            f"Split {split_dir} has mismatched image/label paths: "
            f"{len(img_paths)} images vs {len(label_img_paths)} labels."
        )
    return img_paths, label_img_paths


### ------------------------ command-line tool ------------------------------- 
def cli(args: argparse.Namespace):
    # normalize paths
    img_dir  = Path(args.img_dir).expanduser().resolve()
    model_dir   = Path(args.model_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    
    # require img_dir to exists
    assert img_dir.exists(), f"[ERROR] {img_dir} does not exist."

    ## if use_cht == True, we are bounding predictions only to this area
    use_cht = not args.no_cht

    if args.disable_tensorboard_images:
        os.environ["MICROSAM_LOG_IMAGE_INTERVAL"] = "0"

    val_save_dir = None
    if args.val_save_dir is not None:
        val_save_dir = Path(args.val_save_dir).expanduser().resolve()
        val_save_dir.mkdir(parents=True, exist_ok=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    ## what are the splits for the data 
    partition = ["train", "test", "validation"]

    ### ------------------------ loader variables ---------------------------------- 
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training
    # The name of the checkpoint. The checkpoints will be stored in './checkpoints/<checkpoint_name>'
    mdy = strftime("%m%d%Y", gmtime()) 
    checkpoint_name = f"{args.img_dir_name}_{args.model_type}_{mdy}"
    
    C = 3 if args.rgb_to_grey in ("rgb", "none", "rep_red", "rep_blue", "rep_green") else 1
    patch_shape = (C, args.patch_size, args.patch_size)

    if args.final_hw is None and args.scale_factor is None and isinstance(args.goal_diameter, float):
        scale_factor, med_cell_area, ninety_five_perc_area = find_diameter_aware_scale_factor(input_dir = img_dir / "train",
                                                                  goal_diameter = args.goal_diameter,
                                                        )
    else:
        scale_factor = args.scale_factor
        med_cell_area = 9
        ninety_five_perc_area = 18
    
    ## any crop where we have reasonable cell fragments
    MIN_FRAC_CELLSIZE = max(1, round(float(med_cell_area) * 0.4))
    shared_sampler = MinInstanceSampler(min_num_instances=2, min_size=MIN_FRAC_CELLSIZE)

    callable_raw_transform = RawResizeTransform(
                                rgb_to_grey=args.rgb_to_grey,
                                final_hw=args.final_hw,       
                                scale_factor=scale_factor,
                                model_family="micro_sam",                                
    )
    
    callable_label_transform = LabelResizeTransform(
                                final_hw=args.final_hw,  
                                scale_factor=scale_factor,
    )


    train_img_paths, train_label_img_paths = _load_split_paths(img_dir / "train")
    test_img_paths, test_label_img_paths = _load_split_paths(img_dir / "test")
    print(f"TRAIN IMAGE PATHS {train_img_paths[:5]}")
    print(f"TRAIN LABEL PATHS {train_label_img_paths[:5]}")

    train_loader = sam_training.default_sam_loader(
        raw_paths=train_img_paths,
        raw_key=None,
        label_paths=train_label_img_paths,  
        label_key=None,
        with_segmentation_decoder=args.train_instance_segmentation,
        patch_shape=patch_shape,
        batch_size=args.batch_size,
        is_seg_dataset=True,
        shuffle=True,
        raw_transform=callable_raw_transform,
        label_transform=callable_label_transform,
        sampler=shared_sampler,
        max_sampling_attempts=1000,
        min_size=MIN_FRAC_CELLSIZE,
        is_multi_tensor=False,
    )
    
    test_loader = sam_training.default_sam_loader(
        raw_paths=test_img_paths,
        raw_key=None,
        label_paths=test_label_img_paths, 
        label_key=None,
        with_segmentation_decoder=args.train_instance_segmentation,
        patch_shape=patch_shape,
        batch_size=args.batch_size,
        is_seg_dataset=True,
        shuffle=False,
        raw_transform=callable_raw_transform,
        label_transform=callable_label_transform,
        sampler=shared_sampler,
        max_sampling_attempts=1000,
        min_size=MIN_FRAC_CELLSIZE,
        is_multi_tensor=False,
    )
    
    if args.print_imgs:
        check_loader(train_loader, 4, plt=True)
        # Save the current matplotlib figure
        plt.savefig(os.path.join(output_dir, "train_loader.png"), dpi=300, bbox_inches='tight')
        plt.close()
        check_loader(test_loader, 4, plt=True)
        plt.savefig(os.path.join(output_dir, "test_loader.png"), dpi=300, bbox_inches='tight')
        plt.close()
    
    microsam_epoch_loop(img_dir=img_dir,
                        model_dir = model_dir,
                        output_dir = output_dir,
                        train_loader = train_loader,
                        test_loader = test_loader,
                        rgb_to_grey=args.rgb_to_grey,
                        final_hw=args.final_hw, 
                        scale_factor=scale_factor,
                        patch_shape=patch_shape,
                        checkpoint_name = checkpoint_name,
                        model_type =  args.model_type,
                        n_objects_per_batch = args.n_objects_per_batch,
                        max_epochs = args.max_epochs,
                        epoch_interval = args.epoch_interval,
                        f_one_nonimprove = args.f_one_nonimprove,
                        train_instance_segmentation = args.train_instance_segmentation,
                        tolerance = float(0.01),
                        use_cht=use_cht,
                        prune_tb_events=args.prune_tensorboard_events,
                        val_save_dir=val_save_dir,
                        geom_config=args.geom_config,                        
                        med_cell_area=med_cell_area,
                        batch_size=args.batch_size,
                        ninety_five_perc_area=ninety_five_perc_area,
                        lazy_eval=(not args.no_lazy_eval),
                        eager_test_load=args.eager_test_load)
      
    derived = {
        "img_dir_resolved": str(img_dir),
        "model_dir_resolved": str(model_dir),
        "output_dir_resolved": str(output_dir),
    
        "checkpoint_name": checkpoint_name,
        "model_type": args.model_type,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    
        "rgb_to_grey": args.rgb_to_grey,
        "final_hw": args.final_hw,
        "scale_factor": scale_factor,
        "goal_diameter": args.goal_diameter,
        "patch_shape": list(patch_shape),
    }
    manifests = {
        "train": make_manifest(
            "train",
            train_img_paths,
            train_label_img_paths,
            ),
        "test": make_manifest(
            "test",
            test_img_paths,
            test_label_img_paths,
            ),
    }
    ckpt_dir = model_dir / "checkpoints" / checkpoint_name
    save_run_bundle(out_dir=ckpt_dir, args=args, derived=derived, manifests=manifests)
                        
    return 0 ## ensures ran               

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

### supports both main function and and python - .py running 
if __name__ == "__main__":
    raise SystemExit(main())
  
