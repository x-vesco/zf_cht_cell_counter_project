## Purpose: To find which parameters described in cellpose are most suitable to create cellpose model of **high-res** data
## these images are much larger -- dim = 5076Wx2467H (pixels)
## importing necessary packages 

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'src/zf_cht_cell_counter'))
sys.path.insert(0, src_path)

import a03_cht_patch_proc as cht_proc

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


## area code of Ohio State
random.seed(43210)

## where models will be saved 
save_path = os.path.expanduser('/workspace/ai_imaging_models/models')
## where output csv is saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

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
    ap_mean = ap.mean(axis=0)
    tp_mean = tp.mean(axis=0)
    fp_mean = fp.mean(axis=0)
    fn_mean = fn.mean(axis=0)
    prec_results_dict = {}
    for i, th in enumerate(thresholds):
        recall = tp_mean[i] / (tp_mean[i] + fn_mean[i]) if (tp_mean[i] + fn_mean[i]) > 0 else 0
        f1_score = (2 * ap_mean[i] * recall) / (ap_mean[i] + recall) if (ap_mean[i] + recall) > 0 else 0
        prec_results_dict[f"ap_{th}"] = ap_mean[i]
        prec_results_dict[f"tp_{th}"] = tp_mean[i]
        prec_results_dict[f"fp_{th}"] = fp_mean[i]
        prec_results_dict[f"fn_{th}"] = fn_mean[i]
        prec_results_dict[f"recall_{th}"] = recall
        prec_results_dict[f"f1_score_{th}"] = f1_score

    return(prec_results_dict)


## TEST PARAMETERS -- these are what the loop is based off of 
n_epochs = [10, 20, 50, 100, 200] ## need to see if decay after this range
flow_thresholds = [0.4, 1] ## Took out 0 threshold range (.1-3) higher = more cells
cellprob_thresholds = [-2, -1, 0] ## range (-6 to 6) lower includes more cells
weight_decay =  0.1
learning_rates = [1e-5, 5e-5, 1e-4]
results = [] ## placeholder for results
patch_height = 248

cht_proc.dir_image_proc_cht(root_dir=inf_dir / split_small_dir,
                            cht_train_dir=Path(inf_dir) / split_small_dir / "crop_and_rotated",
                            patch_dir=Path(inf_dir) / split_small_dir / "patches",
                            patch_height=patch_height,
                            cht_final_dim=cht_final_dim["small"],
                            print_img=False,
                            create_weight_maps=False,
                            rotation_marigin=None)
                                            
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

def label_data_extract_fn(roots, root_dir, new_dir, simple_proc=True, cht_crop=False):
    """
    Converts TIFF images to PNG format, moves them to a new directory, and handles associated mask files.
    Args:
        roots (list): List of root names for the images.
        root_dir (str): Directory where the original TIFF images and masks are located.
        new_dir (str): Directory where the converted PNG images and masks will be saved.
        og_seg_npy (bool): If False, will create dictionary for images. If True, will copy the original .seg.npy files.
        ****simple_proc must be True for crop_cht to be False at this moment***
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
    mask_data = []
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
        if os.path.exists(seg_npy_mask) and os.path.exists(png_path) and os.path.exists(mask_image) and simple_proc == True:
            img = io.imread(png_path) # Convert TIFF to numpy array
            img_tp = np.transpose(img, (2, 0, 1)) 
            ## converting to float32 per cellpose documentation 
            img_tp_rescale = img_tp.astype(np.float32) / 255.0
            cht_mask = io.imread(mask_image)
            cht_mask = (cht_mask / 255.0).astype(int)
            print(f"Shape of image {i}: {img_tp_rescale.shape}")
            print(f"Max pix of image {i}: {np.max(img_tp_rescale)}")
            ## creating np from mask
            seg_nump = np.load(seg_npy_mask, allow_pickle=True)
            if cht_crop:
                labels_cht = label(cht_mask)
                rp_cht = regionprops(labels_cht)
                area_int_cht = max(rp_cht, key=lambda r: r.area) ## getting object with largest area
                no_pad_minr, no_pad_minc, no_pad_maxr, no_pad_maxc = area_int_cht.bbox
                ## give 5 pixel padding to increase inference at boundaries
                minr = max(no_pad_minr-5, 0)
                minc = max(no_pad_minc-5, 0)
                maxr = max(no_pad_maxr+5, cht_mask.shape[0])
                maxc = max(no_pad_maxc+5, cht_mask.shape[1])
                seg_nump = seg_nump[minr:maxr, minc:maxc]
                cht_mask = cht_mask[minr:maxr, minc:maxc]
                img_tp_rescale = img_tp_rescale[:, minr:maxr, minc:maxc] ## has different n of dim
            data.append(img_tp_rescale)
            labels.append(seg_nump)
            clean_roots.append(i)
            mask_data.append(cht_mask)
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
    return(clean_roots, data, labels, mask_data)

## getting date and time 
full_stamp = datetime.datetime.now()
mdy = full_stamp.strftime("%m%d%y")


## Train Data -- converting images to pngs, moving to train dataset with mask
train_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cellpose_sam_images/train'
tr_roots, tr_data, tr_labels, tr_mask_data = label_data_extract_fn(train_roots_all, root_dir, train_dir, simple_proc=True, cht_crop=True)

## Test Data -- converting images to pngs, moving to test dataset with mask
test_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cellpose_sam_images/test'
val_roots, val_data, val_labels, val_mask_data = label_data_extract_fn(test_roots_w_hspcs, root_dir, test_dir, simple_proc=True, cht_crop=True)

weight_decay = .001 ### parameter not changed in loop 

## This is the nested loop to test for each parameter (4 in total listed above)
for learning_rate in learning_rates:
    for flow_threshold in flow_thresholds:
         for cellprob_threshold in cellprob_thresholds:
            print(f"Training with LR = {learning_rate}, Flow Th={flow_threshold}, Cellprob Th={cellprob_threshold}")
    
            # start logger (to see training across epochs)
            logger = io.logger_setup()
    
            # DEFINE CELLPOSE MODEL (without size model)
            model = models.CellposeModel(gpu=True)

            for epoch in n_epochs:
                  epoc_spec_name = f"cpsam_{mdy}_lr{learning_rate}_ft{flow_threshold}_ct{cellprob_threshold}_ep{epoch}"
                  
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
                  ### To take out any predictions outside of CHT masks
                  tr_labels = [
                      lbl * (mask > 0)
                      for lbl, mask in zip(tr_labels, tr_mask_data)
                  ]                  
                  test_masks, test_flows, test_styles = model.eval(  # Evaluate on test data
                        val_data,
                        min_size = 3,
                        flow_threshold=flow_threshold,
                        cellprob_threshold=cellprob_threshold
                  )
                  print(f"Epoch {epoch + 1}: Test data - {len(test_masks)} masks generated")
                  
                  ## needs to be global variable for subsequent for loop
                  thresholds = [0.25, 0.5, 0.75]
                  
                  ### To take out any predictions outside of CHT masks
                  test_masks = [
                      pred * (mask > 0)
                      for pred, mask in zip(test_masks, val_mask_data)
                  ]

                  
                  prec_results = flatten_average_precision(val_labels, test_masks, thresholds = thresholds)

                  result_dict = {
                      'starting_model': "cpsam",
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
    
# Convert results to a DataFrame
results_df = pd.DataFrame(results)

# Save results to a CSV file
results_df.to_csv(os.path.join(output_path, "cpsam_"+mdy+"_loop_results.csv"), index=False)
