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
import time
from random import sample
from pathlib import Path
from datetime import datetime 
from shutil import copy2

from stardist import fill_label_holes, random_label_cmap, relabel_image_stardist, calculate_extents, gputools_available
from stardist.matching import matching, matching_dataset
from stardist.models import Config2D, StarDist2D, StarDistData2D

import argparse

## to get correct patches
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', '..', 'zf_cht_cell_counter', 'src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.utils.measure_compute import (
  TrainingMetricsTracker,
  count_trainable_parameters,
  directory_size_bytes,
)

current_dir = os.path.dirname(__file__)
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)
from benchmark_comp.benchmark_utils import (
  RawResizeTransform, 
  LabelResizeTransform,
  build_dir_lists,
  relabel_seg, 
  make_manifest, 
  save_run_bundle, 
  find_diameter_aware_scale_factor,
  save_val_preds,
  annot_agree_recreate
)

def stardist_epoch_loop(model_dir: str,
                        output_dir: str,
                        tr_roots,
                        tr_data,
                        tr_labels,
                        tr_og_hws,
                        test_roots,
                        test_data,
                        test_labels,
                        test_cht_binary,
                        test_og_hws,
                        val_roots,
                        val_data,
                        val_labels,
                        val_cht_binary,
                        val_og_hws,
                        starting_model_name: str | None = None,
                        local_name: str = "stardist_vers_fluo_finetune",
                        max_epochs: int = 800,
                        epoch_interval: int = 10,
                        f_one_nonimprove: int = 50,
                        val_save_dir=None,
                        geom_config: str | None = None,
                        tolerance: float = 0.01,
                        augmenter=None,
                        use_gpu: bool = True):
    '''
    args:
      starting_model_name (str): name of stardist starting model (default: 2D_versatile_fluo)
      local_name (str): model name in chosen model_dir
      model_dir (str): chosen directory to save stardist model
      output_dir (str): output directory to save model's instance seg analysis 
      tr_roots (list of strs): list of names of images 
      tr_data (list of np.darrays): imgs (greyscale) 
      tr_labels (list of np.darrays): integer-labelled cell segmentation  
      test_roots  (list of strs): list of names of images 
      test_data  (list of np.darrays): imgs (greyscale) 
      test_labels (list of np.darrays): integer-labelled cell segmentation 
      test_cht_binary (list of np.darrays): binary {0,1} CHT segmentation
      max_epochs (int): highest number of allowed epochs
      epoch_interval (int): # of epochs between instance segmentation testing
      f_one_nonimprove (int): # of epochs before stopping due to no improvement in F1 score
      tolerance (float): difference between previous F1 score to be considered improvement 
      augmenter: stardist augmenter function or None
      use_gpu (bol): var if gpu with gpu_tools available for training/inference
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
    test_path = output_dir / f"test_{local_name}_start_{starting_model_name}_{mdy}_ap_metrics.csv"
    val_path = output_dir / f"val_{local_name}_start_{starting_model_name}_{mdy}_ap_metrics.csv"
    max_f1 = float(0)
    ## number of intervals for stopping
    temperance = ceil(f_one_nonimprove / epoch_interval)
    non_improve = int(0) ## counter for non improvement at epoch intervals
    ## collecting all interval instance seg 
    inst_dfs = []

    if val_save_dir is not None:
        val_save_dir = Path(val_save_dir).expanduser().resolve()
        val_save_dir.mkdir(parents=True, exist_ok=True)

    preprocess_seconds = time.perf_counter() - preprocess_start
    tracker = TrainingMetricsTracker(
        output_dir=output_dir,
        run_name=f"stardist_{local_name}_{mdy}",
        patch_size=None,
        upscale_factor=None,
    )
    
    ## iterate through each needed epoch
    for ep in epochs:
        tracker.start_epoch(ep, epoch_span=epoch_interval)  
        
        if ep == epoch_interval:
            if starting_model_name is None:
                ## find appropiate # of rays
                n_rays = [2**i for i in range(2,7)]
                scores = []
                ran_rays = []
                for r in tqdm(n_rays):
                    recon_tr_labels = [relabel_image_stardist(lbl, n_rays=r) for lbl in tr_labels]
                    mean_iou = matching_dataset(tr_labels, recon_tr_labels, thresh=0, show_progress=False).mean_true_score
                    scores.append(mean_iou)
                    ran_rays.append(r)
                    if mean_iou >= 0.9:
                        break
                print(f"Chosen # of rays is {ran_rays[-1]} which has an mIOU = {scores[-1]}")
                
                  ## Predict on subsampled grid for efficiency and larger field of view
                grid = (2,2)
                example = tr_data[0]
                # assuming HWC when 3D
                n_channel = 1 if example.ndim == 2 else example.shape[-1]
                conf = Config2D (
                    n_rays       = ran_rays[-1],
                    grid         = grid,
                    use_gpu      = use_gpu,
                    n_channel_in = n_channel,
                )
                model = StarDist2D(conf, name=local_name, basedir=str(model_dir))
                median_size = calculate_extents(list(tr_labels), np.median)
                fov = np.array(model._axes_tile_overlap('YX'))
                print(f"median object size:      {median_size}")
                print(f"network field of view :  {fov}")
                if any(median_size > fov):
                    print("WARNING: median object size larger than field of view of the neural network.")
            else:  ## getting base weights and configuration of chosen starting model
                base_model = StarDist2D.from_pretrained(starting_model_name)
                conf = base_model.config
                model = StarDist2D(conf, name=local_name, basedir=str(model_dir))
                model.keras_model.set_weights(base_model.keras_model.get_weights())

        else:
            model = StarDist2D(None, name=local_name, basedir=str(model_dir)) ## reload model
        
        train_step_start = time.perf_counter()            
        model.train(tr_data,
                    tr_labels,
                    validation_data=(test_data,test_labels),
                    augmenter=augmenter,
                    epochs=epoch_interval)
        tracker.record_step(step_start=train_step_start, samples_in_batch=max(len(tr_data), 1))
        
        ## due to massive compute strain  
        if len(tr_data) > 50:
            indices = sample(range(len(tr_data)), 50)
            sub_tr_data   = [tr_data[i] for i in indices]
            sub_tr_labels = [tr_labels[i] for i in indices]
            model.optimize_thresholds(sub_tr_data, sub_tr_labels)
        else:
            model.optimize_thresholds(tr_data, tr_labels)

        test_preds = [
          model.predict_instances(arr, n_tiles=model._guess_n_tiles(arr), show_tile_progress=False)[0]
          for arr in tqdm(test_data)
        ]
        
        ## comparing instance segmentation at I.O.U >= 0.5
        med_cell_area, ninety_five_perc_area = calc_med_cell_p95(mask=tr_labels,
                                                                 med_cell_area=None,
                                                                 ninety_five_perc_area=None)
                                                                 
        inst_df, _, _ = compare_instance_seg(y_pred = test_preds, 
                                                      img = test_data, 
                                                      mask = test_labels, 
                                                      image_path = test_roots, 
                                                      cht_binary = test_cht_binary, 
                                                      thresholds = [0.50], 
                                                      epoch = ep, 
                                                      train_test = "test",
                                                      cellprob_thresholds = None,
                                                      med_cell_area=med_cell_area, 
                                                      ninety_five_perc_area=ninety_five_perc_area, 
                                                      save_prob_maps = False,
                                                      save_fps_dir = None
                                                      )
        del test_preds
        inst_dfs.append(inst_df) ## add in stats from instance seg 
        tot_tp = inst_df["tp"].sum()
        tot_fp = inst_df["fp"].sum()
        tot_fn = inst_df["fn"].sum()
        tot_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0
        tot_recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0
        tot_f1 = (2*tot_prec*tot_recall) / (tot_prec+tot_recall) if  (tot_prec+tot_recall) > 0 else 0
        tracker.end_epoch()        
        print(f"Epoch {ep}: Test Images - AP = {tot_prec:.3f}, Recall = {tot_recall:.3f}, F1 = {tot_f1:.3f}")

        # --- early stopping
        improved = tot_f1 > (max_f1 + tolerance)
        if improved:
            # reset  and update best score
            non_improve = 0
            max_f1 = tot_f1
            tracker.maybe_mark_best(monitored_metric_value=float(tot_f1), maximize=True)
            
            # save "best" weights (copy the most recent weights file)
            latest_weights = model.logdir / "weights_now.h5"
            best_weights   = model.logdir / "weights_best_f1.h5"
            if latest_weights.exists():
                copy2(latest_weights, best_weights)
                print(f"Saved new best F1 checkpoint: {best_weights}")
        else:
            non_improve += 1
            print(f"No improvement for {non_improve}/{temperance} checks "
                  f"(best F1={max_f1:.3f}, current F1={tot_f1:.3f}, tol={tolerance}).")
        
            if non_improve >= temperance:
                test_df = pd.concat(inst_dfs, axis=0)
                print(f"Early stopping at epoch {ep} "
                      f"(best F1={max_f1:.3f}; last F1={tot_f1:.3f}) "
                      f"(no improvement for {temperance} checks).")
        
                # --- run validation once at stop
                val_preds = [
                    model.predict_instances(arr, n_tiles=model._guess_n_tiles(arr), show_tile_progress=False)[0]
                    for arr in tqdm(val_data)
                ]
                val_df, _, _ = compare_instance_seg(
                    y_pred=val_preds,
                    img=val_data,
                    mask=val_labels,
                    image_path=val_roots,
                    cht_binary=val_cht_binary,
                    thresholds=np.arange(0.2, 0.95, 0.05).tolist(),
                    epoch=ep,
                    train_test="test",
                    cellprob_thresholds=None,
                    med_cell_area=med_cell_area,
                    ninety_five_perc_area=ninety_five_perc_area,
                    save_prob_maps=False,
                    save_fps_dir=None
                )
        
                val_df.to_csv(val_path)
                test_df.to_csv(test_path)
                
                save_val_preds(
                    preds=val_preds,
                    img_paths=val_roots,
                    og_hws=val_og_hws,
                    save_dir=val_save_dir,
                    save_overlap=True,
                )
                ## create stitched full-image dir
                annot_agree_recreate(
                    patch_dir=val_save_dir,
                    geom_config=geom_config,
                    partition="validation"
                )
                
                tracker.finalize(
                    preprocess_seconds=preprocess_seconds,
                    disk_bytes=directory_size_bytes(model_dir),
                    batch_size=None,
                    trainable_params=int(model.keras_model.count_params()),
                    stop_reason="f1_early_stopping",
                    )                
                   
                return model, test_df, med_cell_area, ninety_five_perc_area

    ## if runs to max epoch        
    test_df = pd.concat(inst_dfs, axis = 0)
    print(f"Full training to epoch {ep} Test :(F1 = {tot_f1})")
    val_preds = [
        model.predict_instances(arr, n_tiles=model._guess_n_tiles(arr), show_tile_progress=False)[0]
        for arr in tqdm(val_data)
    ]    
    val_df, _, _ =  compare_instance_seg(y_pred = val_preds, 
                                               img = val_data, 
                                               mask = val_labels, 
                                               image_path = val_roots, 
                                               cht_binary = val_cht_binary, 
                                               thresholds = np.arange(0.2, 0.95, 0.05).tolist(), 
                                               epoch = ep, 
                                               train_test = "test",
                                               cellprob_thresholds = None,
                                               med_cell_area=med_cell_area, 
                                               ninety_five_perc_area=ninety_five_perc_area, 
                                               save_prob_maps = False,
                                               save_fps_dir = None)
    val_df.to_csv(val_path)
    test_df.to_csv(test_path)
    save_val_preds(
        preds=val_preds,
        img_paths=val_roots,
        og_hws=val_og_hws,
        save_dir=val_save_dir,
    )
    
    ## create stitched full-image dir
    annot_agree_recreate(
        patch_dir=val_save_dir,
        geom_config=geom_config,
        partition="validation"
    )
    
    tracker.finalize(
        preprocess_seconds=preprocess_seconds,
        disk_bytes=directory_size_bytes(model_dir),
        batch_size=None,
        trainable_params=int(model.keras_model.count_params()),
        stop_reason="max_epochs",
    )             
    return model, test_df, med_cell_area, ninety_five_perc_area

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Finetune a pre-trained model for HSPC segmentation using Stardist')
    parser.add_argument('--img_dir', metavar='image_directory', type=str, default=str(Path.cwd()),
                        help='Image directory: All images in this directory will be evaluated')
    parser.add_argument('--model_dir', metavar='mdir', type=str, default=str(Path.cwd() / "models"),
                        help='''Model directory: where checkpoints will be saved''')
    parser.add_argument('--output_dir', metavar='odir', type=str, default=str(Path.cwd() / "output"),
                        help='Output directory: Where metrics .csv will be saved')
    parser.add_argument('--local_name', metavar='given_str', type=str, default="stardist_vers_fluo_finetune",
                        help="model name used in .ph file")
    parser.add_argument('--starting_stardist_model', metavar='start_mod', type=str, default="2D_versatile_fluo",
                        help="starting_model_name (str): name of stardist starting model (default: 2D_versatile_fluo)")
    parser.add_argument(
        '--rgb_to_grey',
        choices=['rgb', 'none','stdgreyconv', 'auto', 'pick_red', 'pick_green', 'pick_blue'],
        default='pick_red',
        help='Color handling: rgb=3ch; stdgreyconv=fixed 0.299/0.587/0.114; default = pick_red -- just run on first channel.'
    )
    parser.add_argument('--final_hw', metavar='ph', type=int, default=None,
                    help='Patch size provided to stardist (resized to these dims) Default = None, but should run 256 HW:(256,256)')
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
    parser.add_argument('--f_one_nonimprove', metavar='non_improving_epochs_allowed', type=int, default=50,
                        help='Number of epochs that training loop will run with no improvement in test image loss value')
    parser.add_argument('--max_epochs', type=int, default=500,
                        help='max # of epochs allowed in training')
    parser.add_argument('--epoch_interval', type=int, default=10,
                        help='# of epochs between instance segmentation metrics analysis')
    parser.add_argument('--augmenter', type=bool, default=True,
                        help='True if allowing for augmentation of training data - default = True')
    parser.add_argument('--quick_demo', type=bool, default=False,
                        help='True if want to just run quick demo - default = False')
    parser.add_argument('--pretrained', type=bool, default=True,
                        help='True if want to run on pretrained model - default = True')
    parser.add_argument('--total_memory', type=int, default=48000,
                        help='Total GPU in MiB for training loop')
    parser.add_argument(
        "--no_cht",
        action="store_true",
        help="Disable use of CHT binary masks (default is to use CHT)."
    )                
    parser.add_argument('--val_save_dir', metavar='image_directory', type=str, default=None,
                        help="""Validation Prediction Dir: All validation images in 
                              dir will have .png, _mask.png, _inst.npy, and _seg.npy""")
    parser.add_argument('--geom_config', metavar='config', type=str, default=None,
                        help="""Where CHT and patchwise dims to create full-size stitched""")
    return parser

def cli(args: argparse.Namespace):
    # normalize paths
    output_dir  = Path(args.output_dir).expanduser().resolve()
    model_dir   = Path(args.model_dir).expanduser().resolve()
    img_dir = Path(args.img_dir).expanduser().resolve()

    use_cht = not args.no_cht

    # require img_dir to exists
    assert img_dir.exists(), f"[ERROR] {img_dir} does not exist."
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    pretrained = args.pretrained
    quick_demo = args.quick_demo

    if args.final_hw is None and args.scale_factor is None and isinstance(args.goal_diameter, float):
        scale_factor = find_diameter_aware_scale_factor(input_dir = img_dir / "train",
                                                        goal_diameter = args.goal_diameter,
                                                        )
    else:
        scale_factor = args.scale_factor

    tr_data, tr_labels, tr_mask_data, tr_roots, tr_og_hws = build_dir_lists(
                                                        test_dir=img_dir / "train",
                                                        rgb_to_grey=args.rgb_to_grey,
                                                        final_hw=args.final_hw,
                                                        scale_factor=scale_factor,
                                                        axis="HWC",
                                                        squeeze_img=True
                                                    )
    test_data, test_labels, test_mask_data, test_roots, test_og_hws = build_dir_lists(
                                                        test_dir= img_dir / "test",
                                                        rgb_to_grey=args.rgb_to_grey,
                                                        final_hw=args.final_hw,
                                                        scale_factor=scale_factor,
                                                        axis="HWC",
                                                        squeeze_img=True
                                                    )
    val_data, val_labels, val_mask_data, val_roots, val_og_hws = build_dir_lists(
                                                        test_dir= img_dir / "validation",
                                                        rgb_to_grey=args.rgb_to_grey,
                                                        final_hw=args.final_hw,
                                                        scale_factor=scale_factor,
                                                        axis="HWC",
                                                        squeeze_img=True
                                                    )
    ## flag default to using mask_data
    test_cht = test_mask_data if use_cht else None
    val_cht  = val_mask_data  if use_cht else None                                                    
    
    print(f"Train: imgs={len(tr_data)} labels={len(tr_labels)} cht_masks={len(tr_mask_data)} paths={len(tr_roots)}")
    print(f"Test:  imgs={len(test_data)} labels={len(test_labels)} cht_masks={len(test_mask_data)} paths={len(test_roots)}")
    print(f"Val:   imgs={len(val_data)} labels={len(val_labels)} cht_masks={len(val_mask_data)} paths={len(val_roots)}")
    print(f"use_cht={use_cht}")
    
      ## ensure that we have the right data type and relabelled for seg_npy instance seg
    tr_labels = relabel_seg(tr_labels)
    test_labels = relabel_seg(test_labels)
    val_labels = relabel_seg(val_labels)
    
    axis_norm = (0,1)   ## normalize channels independently
    
      ## normalize like is done in stardist
    tr_data = [normalize(t,1,99.8,axis=axis_norm) for t in tqdm(tr_data)]
    test_data = [normalize(s,1,99.8,axis=axis_norm) for s in tqdm(test_data)]
    val_data = [normalize(v,1,99.8,axis=axis_norm) for v in tqdm(val_data)]
    
      ## Use OpenCL-based computations for data generator during training (requires 'gputools')
    use_gpu = True and gputools_available()
    
    if use_gpu:
        from csbdeep.utils.tf import limit_gpu_memory
        # adjust as necessary: limit GPU memory to be used by TensorFlow to leave some to OpenCL-based computations
        limit_gpu_memory(0.8, total_memory = args.total_memory)
    
    def random_fliprot(img, mask):
        assert img.ndim >= mask.ndim
        axes = tuple(range(mask.ndim))
        perm = tuple(np.random.permutation(axes))
        img = img.transpose(perm + tuple(range(mask.ndim, img.ndim)))
        mask = mask.transpose(perm)
        for ax in axes:
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=ax)
                mask = np.flip(mask, axis=ax)
        return img, mask
    
    def random_intensity_change(img):
        img = img*np.random.uniform(0.6,2) + np.random.uniform(-0.2,0.2)
        return img
    if args.augmenter:
        def augmenter(x, y):
            """Augmentation of a single input/label image pair.
            x is an input image
            y is the corresponding ground-truth label image
            """
            x, y = random_fliprot(x, y)
            x = random_intensity_change(x)
            # add some gaussian noise
            sig = 0.02*np.random.uniform(0,1)
            x = x + sig*np.random.normal(0,1,x.shape)
            return x, y
    else:
        augmenter = None
    
    if quick_demo:
        print (
            "NOTE: This is only for a quick demonstration!\n"
            "      Please set the variable 'quick_demo = False' for proper (long) training.",
            file=sys.stderr, flush=True
        )
        model = StarDist2D.from_pretrained(args.starting_stardist_model)        
        model.train(tr_data, tr_labels, validation_data=(test_data,test_labels), augmenter=augmenter,
                    epochs=2, steps_per_epoch=10)
    
        print("====> Stopping training and loading previously trained demo model from disk.", file=sys.stderr, flush=True)
        model = StarDist2D.from_pretrained('2D_demo')
        return 0 
    else:
        print("Training own model")
        mdy = strftime("%m%d%Y", gmtime())
        use_gpu = True and gputools_available()
        derived = {
            "img_dir_resolved": str(img_dir),
            "model_dir_resolved": str(model_dir),
            "output_dir_resolved": str(output_dir),

            "local_name": args.local_name,
            "starting_stardist_model": args.starting_stardist_model,
            "use_gpu": use_gpu,
            "use_cht": bool(use_cht),

            "rgb_to_grey": args.rgb_to_grey,
            "goal_diameter": args.goal_diameter,
            "final_hw": args.final_hw,
            "scale_factor": scale_factor,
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
        print(val_cht)
        model, comb_df, mca, p95 = stardist_epoch_loop(starting_model_name = args.starting_stardist_model,
                                            local_name = args.local_name,
                                            model_dir = model_dir,
                                            output_dir = output_dir,
                                            tr_roots = tr_roots, 
                                            tr_data = tr_data,
                                            tr_labels = tr_labels,
                                            tr_og_hws=tr_og_hws,
                                            test_roots = test_roots,
                                            test_data=test_data,
                                            test_labels=test_labels,
                                            test_og_hws=test_og_hws,
                                            test_cht_binary =  test_cht,
                                            val_roots = val_roots,
                                            val_data = val_data,
                                            val_labels = val_labels,
                                            val_cht_binary = val_cht,
                                            val_og_hws = val_og_hws,
                                            max_epochs = args.max_epochs,
                                            epoch_interval = args.epoch_interval,
                                            f_one_nonimprove = args.f_one_nonimprove,
                                            val_save_dir=args.val_save_dir,
                                            geom_config=args.geom_config,                                            
                                            tolerance = float(0.001), 
                                            augmenter = augmenter,
                                            use_gpu = use_gpu)
                                            
        derived["med_cell_area"] = float(mca) if mca is not None else None
        derived["ninety_five_perc_area"] = float(p95) if p95 is not None else None
        save_run_bundle(out_dir=output_dir, args=args, derived=derived, manifests=manifests)

        return 0   

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

### supports both main function and and python - .py running 
if __name__ == "__main__":
    raise SystemExit(main())
