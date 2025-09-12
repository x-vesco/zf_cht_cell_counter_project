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

from stardist import fill_label_holes, random_label_cmap, relabel_image_stardist, calculate_extents, gputools_available
from stardist.matching import matching, matching_dataset
from stardist.models import Config2D, StarDist2D, StarDistData2D

import foundational_model_utils as found_utils ## from same directory

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils

def stardist_epoch_loop(model_dir: str,
                        output_dir: str,
                        tr_roots,
                        tr_data,
                        tr_labels,
                        test_roots,
                        test_data,
                        test_labels,
                        test_cht_binary,
                        val_roots,
                        val_data,
                        val_labels,
                        val_cht_binary,
                        starting_model_name: str | None = None,
                        local_name: str = "stardist_vers_fluo_finetune",
                        max_epochs: int = 800,
                        epoch_interval: int = 10,
                        f_one_nonimprove: int = 50,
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

    ## iterate through each needed epoch
    for ep in epochs:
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
                n_channel = 1 ## all are images are grey-scale like stardist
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
                base_model = StarDist2D.from_pretrained("2D_versatile_fluo")
                conf = base_model.config
                model = StarDist2D(conf, name=local_name, basedir=str(model_dir))
                model.keras_model.set_weights(base_model.keras_model.get_weights())

        else:
            model = StarDist2D(None, name=model_name, basedir=str(model_dir)) ## reload model
            
        model.train(tr_data,
                    tr_labels,
                    validation_data=(test_data,test_labels),
                    augmenter=augmenter,
                    epochs=epoch_interval)
        
        ## due to massive compute strain        
        indices = sample(range(len(tr_data)), 50)
        sub_tr_data   = [tr_data[i] for i in indices]
        sub_tr_labels = [tr_labels[i] for i in indices]
        model.optimize_thresholds(sub_tr_data, sub_tr_labels)
        
        test_preds = [
          model.predict_instances(arr, n_tiles=model._guess_n_tiles(arr), show_tile_progress=False)[0]
          for arr in tqdm(test_data)
        ]
        
        ## comparing instance segmentation at I.O.U >= 0.5
        inst_df, mean, ninety =  utils.compare_instance_seg(y_pred = test_preds, 
                                                           img = test_data, 
                                                           mask = test_labels, 
                                                           image_path = test_roots, 
                                                           cht_binary = test_cht_binary, 
                                                           thresholds = [0.50], 
                                                           epoch = ep, 
                                                           train_test = "test",
                                                           cellprob_thresholds = None,
                                                           med_cell_area = 9, 
                                                           ninety_five_perc_area = 14, 
                                                           save_prob_maps = False,
                                                           save_fps_dir = None)
        inst_dfs.append(inst_df) ## add in stats from instance seg 
        tot_tp = inst_df["tp"].sum()
        tot_fp = inst_df["fp"].sum()
        tot_fn = inst_df["fn"].sum()
        tot_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0
        tot_recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0
        tot_f1 = (2*tot_prec*tot_recall) / (tot_prec+tot_recall) if  (tot_prec+tot_recall) > 0 else 0
        print(f"Epoch {ep}: Test Images - AP = {tot_prec:.3f}, Recall = {tot_recall:.3f}, F1 = {tot_f1:.3f}")
        if tot_f1 <= (max_f1+tolerance):
            non_improve += 1
            latest_weights = model.logdir / "weights_now.h5"
            best_weights = model.logdir / "weights_best_f1.h5"
            if latest_weights.exists():
                copy2(latest_weights, best_weights)
                print(f"Saved new best F1 checkpoint: {best_weights}")
            if non_improve >= temperance:
                test_df = pd.concat(inst_dfs, axis = 0)
                print(f"Early stopping at epoch {ep} (F1 = {tot_f1}) (no F1 improvement for {temperance} checks).")
              
                val_preds = [
                    model.predict_instances(arr, n_tiles=model._guess_n_tiles(arr), show_tile_progress=False)[0]
                    for arr in tqdm(val_data)
                ]
                val_df, _, _ =  utils.compare_instance_seg(y_pred =  val_preds, 
                                                           img = val_data, 
                                                           mask = val_labels, 
                                                           image_path = val_roots, 
                                                           cht_binary = val_cht_binary, 
                                                           thresholds = np.arange(0.2, 0.95, 0.05).tolist(),
                                                           epoch = ep, 
                                                           train_test = "test",
                                                           cellprob_thresholds = None,
                                                           med_cell_area = 9, 
                                                           ninety_five_perc_area = 14, 
                                                           save_prob_maps = False,
                                                           save_fps_dir = None)
                val_df.to_csv(val_path)
                test_df.to_csv(test_path)
                return model, comb_df
        else:
            non_improve = 0
            max_f1 = tot_f1
    ## if runs to max epoch        
    test_df = pd.concat(inst_dfs, axis = 0)
    print(f"Full training to epoch {ep} Test :(F1 = {tot_f1})")
    val_preds = [
        model.predict_instances(arr, n_tiles=model._guess_n_tiles(arr), show_tile_progress=False)[0]
        for arr in tqdm(val_data)
    ]    
    val_df, _, _ =  utils.compare_instance_seg(y_pred = val_preds, 
                                               img = val_data, 
                                               mask = val_labels, 
                                               image_path = val_roots, 
                                               cht_binary = val_cht_binary, 
                                               thresholds = range(0.20, 0.95, 0.05), 
                                               epoch = ep, 
                                               train_test = "test",
                                               cellprob_thresholds = None,
                                               med_cell_area = 9, 
                                               ninety_five_perc_area = 14, 
                                               save_prob_maps = False,
                                               save_fps_dir = None)
    val_df.to_csv(val_path)
    test_df.to_csv(test_path)
    return model, comb_df
  
## ALL OF THE VARIABLES THAT NEED TO BE DECLARED -----------------------------          
  ## this TRUE for a quick_demo
quick_demo = False
  ## this is TRUE if want to first train on pretrained database of fluro images
pretrained = True
  
  ## declaring names
model_name = "stardist_vers_fluo_finetune"  
starting_stardist_model = "2D_versatile_fluo"

  ## where output csv is saved
output_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
  ## where models with save
model_dir = "/workspace/ai_imaging_models/models/stardist"

  ## keyence directory
keyence_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations"
  ## chem screen directory 
chemscreen_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root"

## images are (128,128) so now training on larger ROI (256, 256) images
scale_factor = int(2)
patch_height = int(124)

##  -----------------------END OF VARIABLE DECLARATION -------------------------

#   ## creating directories for each group
# training_groups = found_utils.create_crop_image_folders(smaller_dir = keyence_dir,
#                                                         larger_dir =  chemscreen_dir,
#                                                         desired_ph = patch_height,
#                                                         folder_name_prefix = "fitting",
#                                                         combined_name = "combined", 
#                                                         perc_test = 0.1,
#                                                         perc_val = 0.1)
  ## b/c above operation has already been done once
training_groups = ["/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root", 
"/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_tail_image_annotations",
"/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_chem_screen_temp_root"
]

if len(training_groups) == 2:
    small_dir, large_dir = training_groups
elif len(training_groups) == 3:
    combined_dir, small_dir, large_dir = training_groups
else:
    raise ValueError(f"length of output ({len(training_groups)}) of create_crop_image_folders must be 2 or 3")

  ## to load into python objects
train_dir = os.path.join(combined_dir, "patches", "train")
test_dir = os.path.join(combined_dir, "patches", "test")
val_dir = os.path.join(combined_dir, "patches", "validation")
tr_roots, tr_data, tr_labels, tr_mask_data = found_utils.label_data_extract_patch(train_dir, scale_factor = scale_factor, as_gray = True)
test_roots, test_data, test_labels, test_mask_data = found_utils.label_data_extract_patch(test_dir, scale_factor = scale_factor, as_gray = True)
val_roots, val_data, val_labels, val_mask_data = found_utils.label_data_extract_patch(val_dir, scale_factor = scale_factor, as_gray = True)

  ## ensure that we have the right data type and relabelled for seg_npy instance seg
tr_labels = found_utils.relabel_seg(tr_labels)
test_labels = found_utils.relabel_seg(test_labels)
val_labels = found_utils.relabel_seg(val_labels)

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
    limit_gpu_memory(0.8, total_memory = 24000)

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

if quick_demo:
    print (
        "NOTE: This is only for a quick demonstration!\n"
        "      Please set the variable 'quick_demo = False' for proper (long) training.",
        file=sys.stderr, flush=True
    )
    model.train(tr_data, tr_labels, validation_data=(test_data,test_labels), augmenter=augmenter,
                epochs=2, steps_per_epoch=10)

    print("====> Stopping training and loading previously trained demo model from disk.", file=sys.stderr, flush=True)
    model = StarDist2D.from_pretrained('2D_demo')
else:
    print("Training own model")
    model, comb_df = stardist_epoch_loop(starting_model_name = starting_stardist_model,
                                        local_name = model_name,
                                        model_dir = model_dir,
                                        output_dir = output_dir,
                                        tr_roots = tr_roots, 
                                        tr_data = tr_data,
                                        tr_labels = tr_labels,
                                        test_roots = test_roots,
                                        test_data = test_data,
                                        test_labels = test_labels,
                                        test_cht_binary =  test_mask_data,
                                        val_roots = val_roots,
                                        val_data = val_data,
                                        val_labels = val_labels,
                                        val_cht_binary = val_mask_data,
                                        max_epochs = 800,
                                        epoch_interval = int(10),
                                        f_one_nonimprove = int(50),
                                        tolerance = float(0.001), 
                                        augmenter = augmenter)
None;

