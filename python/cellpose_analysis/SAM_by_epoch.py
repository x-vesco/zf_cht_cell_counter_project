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

## torch for interpolation
import torch.nn.functional as F
import torch

## to get correct patches
import foundation_model_utils as found_utils

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)

from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc
from zf_cht_cell_counter import a04_utils as utils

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


## getting date and time 
full_stamp = datetime.datetime.now()
mdy = full_stamp.strftime("%m%d%y")

  ## where models will be saved 
save_path = os.path.expanduser('/workspace/ai_imaging_models/models/cellpose')
if not os.path.exists(save_path):
    os.makedirs(save_path)
    
  ## where output csv is saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose')
if not os.path.exists(output_path):
    os.makedirs(output_path)
    
  ## keyence directory
keyence_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations"
  ## chem screen directory 
chemscreen_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root"

                                                                      
## used in older run ------------------------------------------------------
# ## Train Data -- converting images to pngs, moving to train dataset with mask
# train_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cellpose_sam_images/train'
# tr_roots, tr_data, tr_labels, tr_mask_data = label_data_extract_fn(train_roots_all, root_dir, train_dir, simple_proc=True, cht_crop=True)
# 
# ## Test Data -- converting images to pngs, moving to test dataset with mask
# test_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cellpose_sam_images/test'
# val_roots, val_data, val_labels, val_mask_data = label_data_extract_fn(test_roots_w_hspcs, root_dir, test_dir, simple_proc=True, cht_crop=True)
## used in older run -------------------------------------------------------

weight_decay = .001 ### parameter not changed in loop 
## TEST PARAMETERS -- these are what the loop is based off of 
n_epochs = [10, 20, 50, 100, 200, 400] ## need to see if decay after this range
flow_thresholds = [0.4, 0.7, 1.0] ## Took out 0 threshold range (.1-3) higher = more cells
cellprob_thresholds = [-1, -0.5, 0] ## range (-6 to 6) lower includes more cells
learning_rates = [5e-5]
results = [] ## placeholder for results
scale_factor = int(2)
starting_model = "cpsam"
scale_factor = int(2)
patch_height = 256 // scale_factor

#   ## creating directories for each group
# list_dirs = found_utilscreate_crop_image_folders(smaller_dir = keyence_dir,
#                                             larger_dir =  chemscreen_dir,
#                                             desired_ph = patch_height,
#                                             folder_name_prefix = "fitting",
#                                             combined_name = "combined", 
#                                             perc_test = 0.1,
#                                             perc_val = 0.1)
# training_groups = list_dirs

training_groups = ["/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root", 
"/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_tail_image_annotations",
"/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_chem_screen_temp_root"
]

## This is the nested loop to test for each parameter (4 in total listed above)
for parent_dir in training_groups:
      ## creating training, testing, and validation data
    train_dir = os.path.join(parent_dir, "patches", "train")
    test_dir = os.path.join(parent_dir, "patches", "test")
    val_dir = os.path.join(parent_dir, "patches", "validation")
    tr_roots, tr_data, tr_labels, tr_mask_data = found_utils.label_data_extract_patch(train_dir, scale_factor = scale_factor, as_gray = False)
    test_roots, test_data, test_labels, test_mask_data = found_utils.label_data_extract_patch(test_dir, scale_factor = scale_factor, as_gray = False)
    val_roots, val_data, val_labels, val_mask_data = found_utils.label_data_extract_patch(val_dir, scale_factor = scale_factor, as_gray = False)
    
    for learning_rate in learning_rates:
        for flow_threshold in flow_thresholds:
             for cellprob_threshold in cellprob_thresholds:
                    
                    ## early stopping 
                    patience = 2
                    min_delta = 0.001
                    best_score = 0.0
                    bad = 0
                    best_epoch = 0
                    print(f"Training with LR = {learning_rate}, Flow Th={flow_threshold}, Cellprob Th={cellprob_threshold}")
            
                    # start logger (to see training across epochs)
                    logger = io.logger_setup()
            
                    # DEFINE CELLPOSE MODEL (without size model)
                    model = models.CellposeModel(gpu=True)
        
                    for epoch in n_epochs:
                          epoc_spec_name = f"{parent_dir}_{starting_model}_{mdy}_lr{learning_rate}_ft{flow_threshold}_ct{cellprob_threshold}_ep{epoch}"
                          
                          new_model_path, train_losses, test_losses = train.train_seg(model.net,
                                                                                      train_data=tr_data,
                                                                                      train_labels=tr_labels,
                                                                                      train_files = tr_roots,
                                                                                      # test_data=val_data,
                                                                                      # test_labels=val_labels,
                                                                                      # test_files = val_roots,
                                                                                      batch_size=4,
                                                                                      n_epochs=epoch,
                                                                                      learning_rate=learning_rate,
                                                                                      weight_decay=weight_decay,
                                                                                      save_path = save_path,
                                                                                      model_name=epoc_spec_name)
                            ## To take out any predictions outside of CHT masks
                          tr_labels = [
                              lbl * (mask > 0)
                              for lbl, mask in zip(tr_labels, tr_mask_data)
                          ]  
                          
                          test_pred_masks, test_flows, test_styles = model.eval(  # Evaluate on test data
                                test_data,
                                min_size = 3,
                                flow_threshold=flow_threshold,
                                cellprob_threshold=cellprob_threshold)
                          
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
                          results_df.to_csv(os.path.join(output_path, f"{starting_model}"+mdy+"_loop_results.csv"), index=False)
