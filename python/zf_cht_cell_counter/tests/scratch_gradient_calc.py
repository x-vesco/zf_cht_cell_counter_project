import copy
import os
import torch
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm
from datetime import datetime
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import watershed, relabel_sequential
from skimage.feature import peak_local_max
from scipy.ndimage import find_objects, center_of_mass, mean, distance_transform_edt, label
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects

from cellpose import dynamics

## FROM A04UTILS
from scipy.spatial.distance import cdist
from scipy.ndimage import label as ndi_label, distance_transform_edt, find_objects
from scipy.optimize import linear_sum_assignment
from skimage.measure import label as sk_label, regionprops
from skimage.io import imread
from skimage.morphology import remove_small_objects, dilation, footprint_rectangle
from skimage.segmentation import relabel_sequential, watershed
from skimage.feature import peak_local_max
import scipy.ndimage as ndi
from skimage.color import rgb2gray
from scipy.ndimage import convolve
from scipy.sparse import csr_matrix 

from zf_cht_cell_counter import a04_utils as utils

## monthdayyear str -- first ran on 07-02-2025
mdy = datetime.now().strftime("%m%d%y")

## expand path -- list all files in directory
root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/all_chemscreen_imgs')
all_files = os.listdir(root_dir)

## output path
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
## filename 
output_file = (f"comparing_instance_seg_metrics_{os.path.basename(root_dir)}_{mdy}.csv")
output_csv = os.path.join(output_path, output_file)


root_names = list(set(
     f.split("_mask.png")[0] if f.endswith("_mask.png") 
     else f.split(".json")[0] if f.endswith(".json") 
     else f.split(".tif")[0] if f.endswith(".tif") 
     else None
     for f in all_files
     if f.endswith("_mask.png") or f.endswith(".json") or f.endswith(".tif")
))

def binary_mask_to_2d_flow(seg_np_masks, pad = int(5)):
    '''
    Arg:
    seg_npy_binary_mask (np.array (2D)) : seg_npy np.array with 0,1,2 N unique cell masks
    pad (int) : how much padding to each ROI to ensure gradients. Default is 2
    Output:
    grad_map(np.array) [2, H, W]: Where 1st term is Y-Axis Displacement, 2nd term is X-Axis Displacement
    '''
    H, W = np.shape(seg_np_masks)
    grad_xy = np.zeros((2, H, W), dtype=np.float32)
    
    # 1) find each object’s bbox
    props = regionprops(seg_np_masks)
    for p in props:
        label = p.label
        # bounding box: (min_row, min_col, max_row, max_col)
        minr, minc, maxr, maxc  = p.bbox
        mask_roi = (seg_np_masks[minr:maxr, minc:maxc] == label).astype(np.uint8)
    
        pad = pad  # pad by 2px to ensure gradients at end
        mask_pad = np.pad(mask_roi, pad, mode='constant')
        dist = distance_transform_edt(mask_pad) # ompute EDT
    
        gy, gx = np.gradient(dist) ## gradient
    
        ## THIS MAKES THE ASSUMPTION THAT NO OVERLYING CELLS
        ## IF THERE IS OVERLYING CELLS -- THEY WILL ADD ONTO EACH OTHER
        ## COULD GET VALUES < -1 or > 1
        gy = gy[pad:-pad, pad:-pad] ## take out pad
        gx = gx[pad:-pad, pad:-pad] ## take out pad
        grad_xy[0, minr:maxr, minc:maxc] += gy ## add back to grad with 0s
        grad_xy[1, minr:maxr, minc:maxc] += gx ## add back to grad with 0s
        
    return(grad_xy)

all_flows = []
all_metrics = []


for root_name in root_names:
    seg_cell_path = os.path.join(root_dir, f"{root_name}_seg.npy")
    if os.path.exists(seg_cell_path):

        seg_np = (np.load(seg_cell_path, allow_pickle = True)) 
        if isinstance(seg_np, np.ndarray) and seg_np.dtype == object:
            seg_np = seg_np.item()
            seg = seg_np.get("masks", seg_np)  # fallback if key differs
        else:
            seg = seg_np

        cell_areas = []
        np_seg_props = regionprops(seg)
        for n in np_seg_props:
              cell_areas.append(n.area)
        if len(cell_areas) > 1:
            med_cell_area = np.median(cell_areas)
            ninety_five_perc_area = np.percentile(cell_areas, 95)

for root_name in root_names:
    img_path  = os.path.join(root_dir, f"{root_name}.png")
    cht_mask_path = os.path.join(root_dir, f"{root_name}_mask.png")
    seg_cell_path = os.path.join(root_dir, f"{root_name}_seg.npy")
    if os.path.exists(seg_cell_path):
        
        seg_np = (np.load(seg_cell_path, allow_pickle = True)) 
        if isinstance(seg_np, np.ndarray) and seg_np.dtype == object:
            seg_np = seg_np.item()
            seg = seg_np.get("masks", seg_np)  # fallback if key differs
        else:
            seg = seg_np

        seg_np_binary = (seg > 0).astype(int)
        seg_npy_flt = seg_np_binary.astype(float) - 0.1
        built_flows = binary_mask_to_2d_flow(seg) 
        
        pil_image = Image.open(img_path).convert("L")
        img_np_grey = np.array(pil_image)

        ## baseline connected components 
        cc_label = label(seg_np_binary)
        cc_label_mask = cc_label[0]
        
        ## do not want cc_label_mask with many 1-pixel peaks
        cc_label_mask_no_smalls = remove_small_objects(cc_label_mask, min_size=4)
        cc_label_mask_seq, _, _ = relabel_sequential(cc_label_mask_no_smalls)
                
        # intensity-based peaks per component
        coords = peak_local_max(
            img_np_grey,
            labels=cc_label_mask_seq, 
            min_distance=2, 
            num_peaks_per_label=5)
        
        #  coords to marker image
        local_max = np.zeros_like(img_np_grey, dtype=bool)
        local_max[tuple(coords.T)] = True
        markers = ndi.label(local_max)[0]
        
        # apply watershed (only inside mask)
        watershed_mask = watershed(-img_np_grey, markers=markers, mask=seg_np_binary)
        
        watershed_min, _, _ = relabel_sequential(watershed_mask)

        fps_mask =utils.fps_whole_one_img(wshd_mask = watershed_min, 
                                    img_np = img_np_grey,
                                    med_cell_area = med_cell_area, 
                                    ninety_five_perc_area= ninety_five_perc_area,
                                    niter = 20)

        recop_masks = dynamics.compute_masks(built_flows, seg_npy_flt, p=None, niter=2000, 
        cellprob_threshold=0.1, flow_threshold=0.0, do_3D=False, min_size=2, 
        max_size_fraction=0.1, device=torch.device("cpu"))

        ## finding right binding boxes to viz images
        ys, xs = np.where(recop_masks > 0)
        if len(xs) > 0 and len(ys) > 0:
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()  
            
            bbox_recop = recop_masks[y_min-1:y_max+1, x_min-1:x_max+1]
            bbox_cc = cc_label_mask[y_min-1:y_max+1, x_min-1:x_max+1]
            bbox_wshd = watershed_mask[y_min-1:y_max+1, x_min-1:x_max+1]
            
            ## ground truth
            gt_mask_np = seg[y_min-1:y_max+1, x_min-1:x_max+1]
        
            # Create an RGB overlay mask
            rgb_arr_recop = np.zeros((bbox_recop.shape[0], bbox_recop.shape[1], 3), dtype=np.uint8)

            # Define colors
            color_pred = [255, 0, 0]  # Red for prediction only
            color_gt = [255, 255, 255]  # White for ground truth only
            color_overlap = [0, 0, 255] # Blue for overlap (both masks)
        
            # Apply colors based on mask values
            rgb_arr_recop[(bbox_recop != 0) & (gt_mask_np != 0)] = color_overlap  # Overlap → Blue
            rgb_arr_recop[(bbox_recop != 0) & (gt_mask_np == 0)] = color_pred     # Prediction only → Red
            rgb_arr_recop[(bbox_recop == 0) & (gt_mask_np != 0)] = color_gt     # GT only → White

            y_size, x_size = gt_mask_np.shape
            scale = 4 / 100  ## scale factor from pixels
            
            fig_width = x_size * scale
            fig_height = y_size * scale * 6  # 6 rows
            
            fig, axes = plt.subplots(6, 1, figsize=(fig_width, fig_height), constrained_layout=True)

            for ax in axes:
                ax.axis("off")
            ### gets labels for it for the max of the number of things 10 is cushion 
            cmap = plt.get_cmap('nipy_spectral', (np.max(gt_mask_np)+10))

            axes[0].imshow(built_flows[0][y_min-1:y_max+1, x_min-1:x_max+1], cmap='RdBu')
            axes[0].text(0.98, 0.02, 'Flow (Y)', transform=axes[0].transAxes,
              fontsize=6, color='black', ha='right', va='bottom')
            axes[1].imshow(built_flows[1][y_min-1:y_max+1, x_min-1:x_max+1], cmap='RdBu')
            axes[1].text(0.98, 0.02, 'Flow (X)', transform=axes[1].transAxes,
              fontsize=6, color='black', ha='right', va='bottom')
            axes[2].imshow(gt_mask_np, cmap = cmap)
            axes[2].text(0.98, 0.02, 'GT', transform=axes[2].transAxes,
              fontsize=6, color='white', ha='right', va='bottom')
            axes[3].imshow(rgb_arr_recop)
            axes[3].text(0.98, 0.02, 'Cellpose', transform=axes[3].transAxes,
              fontsize=6, color='white', ha='right', va='bottom')
            axes[4].imshow(bbox_cc, cmap = cmap)
            axes[4].text(0.98, 0.02, 'CC', transform=axes[4].transAxes,
              fontsize=6, color='white', ha='right', va='bottom')
            axes[5].imshow(bbox_wshd, cmap = cmap)
            axes[5].text(0.98, 0.02, 'WSHD', transform=axes[5].transAxes,
              fontsize=6, color='white', ha='right', va='bottom')

            plt.show()


            
        thresholds = [0.25, 0.5, 0.75]
        for thresh in thresholds:
            ap_recop, tp_recop, fp_recop, fn_recop = map(float, utils.average_precision(seg, recop_masks, threshold=thresh))
            ap_cc, tp_cc, fp_cc, fn_cc = map(float, utils.average_precision(seg, cc_label_mask, threshold=thresh))
            ap_fps, tp_fps, fp_fps, fn_fps = map(float, utils.average_precision(seg, fps_mask, threshold=thresh))
            
            improvement = ap_fps - ap_cc


            metric_dict = {
                "file": root_name,
                "threshold": thresh,
                "ap_recop": ap_recop,
                "tp_recop": tp_recop,
                "fp_recop": fp_recop,
                "fn_recop": fn_recop,
                "ap_cc": ap_cc,
                "tp_cc": tp_cc,
                "fp_cc": fp_cc,
                "fn_cc": fn_cc,
                "ap_fps": ap_fps,
                "tp_fps": tp_fps,
                "fp_fps": fp_fps,
                "fn_fps": fn_fps,  
            }
            all_metrics.append(metric_dict)
            
            print(f"Image {root_name}: \n     AP: Cellpose Compute Mask Fxn: {ap_recop:.3f} \n    FPS:  AP: {ap_fps:.3f} FP: {fp_fps:.0f} FN: {fn_fps:.0f} \n    Watershed Improvement from Connected Components {improvement:.3f}")

metrics_df = pd.DataFrame(all_metrics) ## df 

metrics_df.to_csv(output_csv)

  
  





  
  
