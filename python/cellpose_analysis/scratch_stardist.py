## scatch for stardist training -- uses tensorflow and conda-env stardist_env

from __future__ import print_function, unicode_literals, absolute_import, division
import sys
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from glob import glob
from tqdm import tqdm
from csbdeep.utils import Path, normalize

from stardist import fill_label_holes, random_label_cmap, relabel_image_stardist, calculate_extents, gputools_available
from stardist.matching import matching, matching_dataset
from stardist.models import Config2D, StarDist2D, StarDistData2D

import foundational_model_utils as found_utils

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils


def stardist_epoch_loop(starting_model_name = "2D_versatile_fluo",
                        local_name = "stardist_vers_fluo_finetune",
                        model_dir: str,
                        tr_roots, 
                        tr_data,
                        tr_labels,
                        test_roots,
                        test_data,
                        test_labels,
                        cht_binary,
                        max_epochs = 800,
                        epoch_interval = int(10),
                        f_one_nonimprove = int(20)):
    epochs = range(range(epoch_interval, (max_epochs+1), epoch_interval))
    model_dir = Path(model_dir).expanduser().resolve()
    max_f1 = float(0)
    
    
    ## iterate through each needed epoch
    for ep in epochs:
        if ep == epoch_interval:
            model = StarDist2D.from_pretrained(starting_model_name,
                                              name = local_name,
                                              basedir= model_dir)
        else:
            model = StarDist2D(None, name=model_name, basedir=model_dir) ## reload model
            
        model.train(tr_data,
                tr_labels,
                validation_data=(test_data,test_labels),
                augmenter=augmenter,
                epochs=epoch_interval)
                
        model.optimize_thresholds(test_data,test_labels)
        test_preds = [model.predict_instances(arr, n_tiles=model._guess_n_tiles(arr), show_tile_progress=False)[0]
              for arr in tqdm(test_data)]
        
        ## comparing instance segmentation  
        inst_df, mean, ninety =  utils.compare_instance_seg(y_pred = test_preds, 
                                                       img = test_data, 
                                                       mask = test_labels, 
                                                       image_path = test_roots, 
                                                       cht_binary = cht_binary, 
                                                       thresholds = [0.50], 
                                                       epoch = ep, 
                                                       train_test = "test",
                                                       cellprob_thresholds = None,
                                                       med_cell_area = 9, 
                                                       ninety_five_perc_area = 14, 
                                                       save_prob_maps = False,
                                                       save_fps_dir = None)
          tot_tp = inst_df["tp"].sum()
          tot_fp = inst_df["fp"].sum()
          tot_fn = inst_df["fn"].sum()
          tot_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0
          tot_recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0
          tot_f1 = (2*tot_prec*tot_recall) / (tot_prec+tot_recall) if  (tot_prec+tot_recall) > 0 else 0
          
          if tot_f1 < max_f1:
              non_improve += 1
              if non_improve == temperance:
                  break
          else:
              non_improve = 0
              max_f1 = tot_f1
              
          
  ## this TRUE for a quick_demo
quick_demo = False
  ## this is TRUE if want to first train on pretrained database of fluro images
pretrained = True
        
  ## where output csv is saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist')
if not os.path.exists(output_path):
    os.makedirs(output_path)
    
  ## keyence directory
keyence_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations"
  ## chem screen directory 
chemscreen_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root"

## images are (128,128) so now training on larger ROI (256, 256) images
scale_factor = int(2)
patch_height = int(124)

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
test_roots, test_data, test_labels, tcest_mask_data = found_utils.label_data_extract_patch(test_dir, scale_factor = scale_factor, as_gray = True)
val_roots, val_data, val_labels, val_mask_data = found_utils.label_data_extract_patch(val_dir, scale_factor = scale_factor, as_gray = True)

  ## ensure that we have the right data type and relabelled for seg_npy instance seg
tr_labels = found_utils.relabel_seg(tr_labels)
test_labels = found_utils.relabel_seg(test_labels)
val_labels = found_utils.relabel_seg(val_labels)


print(df)
df.to_csv("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist/test_compare_seg.csv")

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

if pretrained:
    model = StarDist2D.from_pretrained('2D_versatile_fluo')
else:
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

      ## Predict on subsampled grid for increased efficiency and larger field of view
    grid = (2,2)
    # Training on 1-channel like example
    n_channel = 1
    conf = Config2D (
        n_rays       = ran_rays[-1],
        grid         = grid,
        use_gpu      = use_gpu,
        n_channel_in = n_channel,
    )
    print(conf)
    vars(conf)
    model = StarDist2D(conf, name='stardist', basedir='models')

median_size = calculate_extents(list(tr_labels), np.median)
fov = np.array(model._axes_tile_overlap('YX'))
print(f"median object size:      {median_size}")
print(f"network field of view :  {fov}")
if any(median_size > fov):
    print("WARNING: median object size larger than field of view of the neural network.")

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
    model.train(tr_data, tr_labels, validation_data=(test_data,test_labels), augmenter=augmenter)
None;

