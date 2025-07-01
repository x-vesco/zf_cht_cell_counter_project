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
from cellpose import io, metrics, dynamics
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from scipy.ndimage import find_objects, center_of_mass, mean, distance_transform_edt, label
from skimage.measure import regionprops

## expand path -- list all files in directory
root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_images_rotated_padded_by_predictions')
all_files = os.listdir(root_dir)

root_names = list(set(
     f.split("_mask.png")[0] if f.endswith("_mask.png") 
     else f.split(".json")[0] if f.endswith(".json") 
     else f.split(".tif")[0] if f.endswith(".tif") 
     else None
     for f in all_files
     if f.endswith("_mask.png") or f.endswith(".json") or f.endswith(".tif")
))



max_heights = []
max_widths = []

for root_name in root_names:
      img_path  = os.path.join(root_dir, f"{root_name}.png")
      cht_mask_path = os.path.join(root_dir, f"{root_name}_mask.png")
      seg_cell_path = os.path.join(root_dir, f"{root_name}_seg.npy")
      if os.path.exists(cht_mask_path):
          pil_mask_image = Image.open(cht_mask_path).convert("L")
          mask_np = np.array(pil_mask_image)
          labeled_mask, _ = label(mask_np)
          regions = regionprops(labeled_mask)
          if len(regions) > 0:
              cht_reg = max(regions, key=lambda r: r.area)
              cht_bb = cht_reg.bbox
              max_h = cht_bb[2] - cht_bb[0]
              max_w = cht_bb[3] - cht_bb[1]
              
              fig = plt.figure()
              ax = fig.add_subplot()
              fig.subplots_adjust(top=0.85)
              
              ax.text(0.95, 0.01, f"Max Height: {max_h}",
              verticalalignment='bottom', horizontalalignment='right',
              transform=ax.transAxes,
              color='red', fontsize=12)
              
              plt.imshow(pil_mask_image)
              plt.show()
              
              print(root_name)
              print(max_h)
              print(max_w)
              max_heights.append(max_h)
              max_widths.append(max_w)
