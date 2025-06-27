import copy
import os
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm
from datetime import datetime


from scipy.ndimage import find_objects, center_of_mass, mean, distance_transform_edt
from skimage.measure import regionprops

root_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root'

## expand path -- list all files in directory
root_dir = os.path.expanduser(root_dir)
all_files = os.listdir(root_dir)

root_names = list(set(
     f.split("_mask.png")[0] if f.endswith("_mask.png") 
     else f.split(".json")[0] if f.endswith(".json") 
     else f.split(".tif")[0] if f.endswith(".tif") 
     else None
     for f in all_files
     if f.endswith("_mask.png") or f.endswith(".json") or f.endswith(".tif")
))

def binary_mask_to_2d_flow(seg_np_masks, pad = int(2)):
    '''
    Arg:
    seg_npy_binary_mask (np.array (2D)) : seg_npy np.array with 0,1,2 N unique cell masks
    pad (int) : how much padding to each ROI to ensure gradients. Default is 2
    Output:
    grad_map(np.array) [2, H, W]: Where 1st term is Y-Axis Displacement, 2nd term is X-Axis Displacement
    '''
    H, W = seg_np_masks.shape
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
for root_name in root_names:
    img_path  = os.path.join(root_dir, f"{root_name}.png")
    cht_mask_path = os.path.join(root_dir, f"{root_name}_mask.png")
    seg_cell_path = os.path.join(root_dir, f"{root_name}_seg.npy")
    if os.path.exists(seg_cell_path):
      seg_y = seg_cell_path
      print(seg_cell_path)
      seg_np = np.load(seg_y, allow_pickle = True).item()

      ## one mask
      seg_np_masks = seg_np["masks"]
      
      flows = binary_mask_to_2d_flow(seg_np_masks)
      
      all_flows.append(flows)
  
  
  
for i, n in enumerate(all_flows):
    plt.imshow(n[0], cmap='RdBu', origin='lower')
    plt.show()
    plt.imshow(n[1], cmap='RdBu', origin='lower')
    plt.show()




  
  
