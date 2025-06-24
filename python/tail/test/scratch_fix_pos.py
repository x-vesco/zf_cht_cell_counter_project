import copy
import os
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from numpy import linalg as LA
from tqdm import tqdm
from datetime import datetime


from scipy.ndimage import find_objects, center_of_mass, mean, distance_transform_edt

root_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root'

## expand path 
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

for root_name in root_names:
    img_path  = os.path.join(root_dir, f"{root_name}.png")
    cht_mask_path = os.path.join(root_dir, f"{root_name}_mask.png")
    seg_cell_path = os.path.join(root_dir, f"{root_name}_seg.npy")
    if os.path.exists(seg_cell_path):
      seg_y = seg_cell_path
    
      seg_np = np.load(seg_y, allow_pickle = True).item()
      
      ## one mask
      seg_np_masks = seg_np["masks"]
      
      mask_to_gradient_map(seg_np_masks)
    
def mask_to_gradient_map(seg_npy_binary_mask):
    '''
    Arg:
    seg_npy_binary_mask (np.array (2D)) : seg_npy np.array with 0,1,2 N unique cell masks
    Output:
    grad_map(np.array) [2, H, W]: Where 1st term is Y-Axis Displacement, 2nd term is X-Axis Displacement
    
    '''
    labels = np.unique(seg_np_masks)
    labels = labels[labels != 0] 
    des_H, des_W = np.shape(seg_np_masks)
    
    blank_grad_map = np.zeros((2, des_H, des_W), dtype=float)
    
    for i in labels:
        spec_mask = (seg_np_masks == i).astype(np.uint8)
        spec_dist_mask = distance_transform_edt(spec_mask)
        spec_grad_mask = np.gradient(spec_dist_mask)
        blank_grad_map += spec_grad_mask
    print("Gradient Map Calculated")
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))   # 1 row × 2 columns
    
    # first image
    axes[0].imshow(blank_grad_map[0], vmin=-1, vmax=1, cmap='RdBu_r')
    axes[0].set_title('Y Axis Displacement')
    
    # second image
    axes[1].imshow(blank_grad_map[1], vmin=-1, vmax=1, cmap='RdBu_r')
    axes[1].set_title('X Axis Displacement')
    
    fig.tight_layout()                  
    
    plt.show()
  
    return(blank_grad_map)





