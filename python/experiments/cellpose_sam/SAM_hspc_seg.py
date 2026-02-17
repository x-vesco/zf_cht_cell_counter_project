from PIL import Image
import numpy as np
from cellpose import models, core, io, plot, metrics, utils, train
from pathlib import Path
from tqdm import trange
import matplotlib.pyplot as plt
import os
import random
import shutil
import pandas as pd
import datetime
import re

## FUNCTIONS NEEDED THROUGHOUT -----------------------------------
def calculate_indiv_accuracies(exp, cal):
    if len(exp) != len(cal):
        raise ValueError("Lengths of experimental and calculated data do not match.")
    return [100 * (1 - abs((c - e) / e)) for e, c in zip(exp, cal)]
  
def flatten_average_precision_per_mask(masks_true, masks_pred, threshold):
    """
    comp AP, TP, FP, FN, recall, and F1 for each mask and each threshold.
    args:
        masks_true (list of np.ndarray): List of ground truth masks (one per image).
        masks_pred (list of np.ndarray): List of predicted masks (one per image).
        threshold (list of float): IOU thresholds.
    return:
        list of dicts: Each dict corresponds to an image and contains metrics per threshold.
    """
    ap_all, tp_all, fp_all, fn_all = metrics.average_precision(masks_true, masks_pred, threshold)
    results_per_image = []
    for img_idx in range(len(masks_true)):
          result = {}
          if np.max(masks_pred[img_idx]) > 0:
              for i, th in enumerate(threshold):
                      ap = ap_all[img_idx, i]
                      tp = tp_all[img_idx, i]
                      fp = fp_all[img_idx, i]
                      fn = fn_all[img_idx, i]
                      recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                      f1_score = (2 * ap * recall) / (ap + recall) if (ap + recall) > 0 else 0
                      result[f"ap_{th}"] = ap
                      result[f"tp_{th}"] = tp
                      result[f"fp_{th}"] = fp
                      result[f"fn_{th}"] = fn
                      result[f"recall_{th}"] = recall
                      result[f"f1_score_{th}"] = f1_score
          else:
            for i, th in enumerate(threshold):
              result[f"ap_{th}"] = float('nan')
              result[f"tp_{th}"] = float('nan')
              result[f"fp_{th}"] = float('nan')
              result[f"fn_{th}"] = float('nan')
              result[f"recall_{th}"] = float('nan')
              result[f"f1_score_{th}"] = float('nan')
          results_per_image.append(result) ## nan means that we have no cells 
    
    return results_per_image ## dictionary 

##-----------------------------------------------------------------

## getting date and time 
full_stamp = datetime.datetime.now()
mdy = full_stamp.strftime("%m%d%y")

## greyscale 
channels = [0, 0]

io.logger_setup() # run this to get printing of progress

#Check if colab notebook instance has GPU access
if core.use_gpu()==False:
  raise ImportError("No GPU access, change your runtime")

model = models.CellposeModel(gpu=True)


# root path for all images and annotations
root_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_images_rotated_padded_by_predictions")
output_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# Collect unique root names
all_files = os.listdir(root_dir)
root_names = list(set(
    f.split("_mask.png")[0] if f.endswith("_mask.png") 
    else f.split(".json")[0] if f.endswith(".json") 
    else f.split(".tif")[0] if f.endswith(".tif") 
    else None
    for f in all_files
    if f.endswith("_mask.png") or f.endswith(".json") or f.endswith(".tif")
))
hspc_annot_names = list() 
hspc_no_annot_names = list()

for root_name in root_names:
    if os.path.exists(os.path.join(root_dir,root_name+'_seg.npy')): 
        hspc_annot_names.append(root_name)
    else:
        hspc_no_annot_names.append(root_name)

## 70% clean goes to train_data 
train_roots_w_hspcs = random.sample(hspc_annot_names, k = round(len(hspc_annot_names)*.7))
## 30% goes to test_data 
test_roots_w_hspcs = list(set(hspc_annot_names) - set(train_roots_w_hspcs))

## adding in all no hspcs annotation to training data
train_roots_all = train_roots_w_hspcs + hspc_no_annot_names

def label_data_extract_fn(roots, root_dir, new_dir, simple_proc=True):
    """
    Converts TIFF images to PNG format, moves them to a new directory, and handles associated mask files.
    Args:
        roots (list): List of root names for the images.
        root_dir (str): Directory where the original TIFF images and masks are located.
        new_dir (str): Directory where the converted PNG images and masks will be saved.
        og_seg_npy (bool): If False, will create dictionary for images. If True, will copy the original .seg.npy files.
    """
    ## expand path 
    new_dir = os.path.expanduser(new_dir)
    root_dir = os.path.expanduser(root_dir)

    ## create directory if does not exist
    if not os.path.exists(new_dir):
        os.makedirs(new_dir)
    
    data = []
    labels = []
    clean_roots = []
    for i in roots:
        tif_image = os.path.join(root_dir,i+'.tif')
        mask_image = os.path.join(root_dir,i+'_mask.png')
        png_path = os.path.join(root_dir,i+'.png')
        seg_npy_mask = os.path.join(root_dir,i+'_seg.npy')

        # ensure all have masks 
        if os.path.exists(mask_image):
            shutil.copy(png_path, os.path.join(new_dir,i+'.png'))
            shutil.copy(mask_image, os.path.join(new_dir,i+'_mask.png'))
        else:
            print(f"No mask_png path for {png_path}")
        if os.path.exists(seg_npy_mask) and os.path.exists(png_path) and simple_proc == True:
            img = io.imread(png_path) # Convert TIFF to numpy array
            img_tp = np.transpose(img, (2, 0, 1)) 
            ## converting to float32 per cellpose documentation 
            img_tp_rescale = img_tp.astype(np.float32) / 255.0
            data.append(img_tp_rescale)
            print(f"Shape of image {i}: {img_tp_rescale.shape}")
            print(f"Max pix of image {i}: {np.max(img_tp_rescale)}")
            ## creating np from mask
            seg_nump = np.load(seg_npy_mask, allow_pickle=True)
            labels.append(seg_nump)
            clean_roots.append(i)
        elif os.path.exists(seg_npy_mask) and simple_proc == False:
            # Open the TIFF image
            tif_load_image = Image.open(tif_image)
            # Convert the image to JPEG format
            png_image = tif_load_image.convert("RGB")
            # Save the JPEG image
            png_image.save(png_path)
            shutil.copy(seg_npy_mask, os.path.join(new_dir,i+'_seg.npy')) 
        else:  
            print(f"No _seg.npy path for {seg_npy_mask}")
    return(clean_roots, data, labels)


## Train Data -- converting images to pngs, moving to train dataset with mask
train_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cellpose_sam_images/train'
tr_roots, tr_data, tr_labels = label_data_extract_fn(train_roots_all, root_dir, train_dir, simple_proc=True)

## Test Data -- converting images to pngs, moving to test dataset with mask
test_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cellpose_sam_images/test'
val_roots, val_data, val_labels = label_data_extract_fn(test_roots_w_hspcs, root_dir, test_dir, simple_proc=True)

## All Data -- moving to temporary path and getting object for all data to send to eval
temp_all_dri = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cellpose_sam_images/all'
all_roots, all_data, all_labels = label_data_extract_fn(root_names, root_dir, test_dir, simple_proc=True)

## defaults provide by the tutorial at github-cellpose/notebooks/run_Cellpose-SAM.ipynb 
flow_threshold = 0.2
cellprob_threshold = 0.0
tile_norm_blocksize = 0

print("running cellpose-SAM")
all_pred_masks, all_flows, all_styles = model.eval(all_data, batch_size=32, flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold, min_size=3,
                                  normalize={"tile_norm_blocksize": tile_norm_blocksize})

n_all_masks = [] 
for j in all_pred_masks:
      max_value = np.max(j)  # Get the maximum value of the mask
      n_all_masks.append(max_value)  # Append the max value to the list
avg_calc = np.mean(n_all_masks)
print(f"Untrained Base SAM Model - {len(n_all_masks)} masks generated")
print(f"Untrained Base SAM Model - {avg_calc} average number of predicted cells")


indiv_accuracy = calculate_indiv_accuracies(all_labels, all_pred_masks)
indiv_metric = flatten_average_precision_per_mask(all_labels, all_pred_masks, threshold = [0.25, 0.5, 0.75])

# all into one df
base_sam_df = pd.DataFrame(indiv_metric)
base_sam_df["n_pred_cells"] = n_all_masks
base_sam_df["indiv_accuracy"] = indiv_accuracy
base_sam_df["filename"] = all_roots

# show results
print(base_sam_df.head())

# to csv
base_sam_df.to_csv(os.path.join(output_dir, mdy+"sam_cellpose_base_model.csv"), index=False)
                                  


