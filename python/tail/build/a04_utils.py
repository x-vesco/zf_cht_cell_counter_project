import copy
import os
import random
import shutil
from math import atan2, cos, sin, pi, log, sqrt
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
from numpy import linalg as LA
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from torchvision.transforms import Grayscale
from tqdm import tqdm
from datetime import datetime
import pandas as pd
from statistics import stdev

## realated to instance segmentation 
from scipy import ndimage as ndi
from skimage.segmentation import watershed, relabel_sequential
from skimage.feature import peak_local_max
from scipy.ndimage import find_objects, center_of_mass, mean, distance_transform_edt, label
from skimage.measure import regionprops, label
from skimage.morphology import remove_small_objects, dilation, footprint_rectangle
from cellpose import io, metrics, dynamics

def compute_pos_weight(dir, 
                      mask_type = "hspc", 
                      mask_suffix = "_seg.npy", 
                      squareroot = True):
    '''
    Computes the positive weight for a given directory -- allows for appropiate
    penalty for false negatives
    
    args:
      directory (where all training images/masks are)
      mask_type (str): hspc or tail -- semantic segmenation ROI
      sqrt (take square-root of pos_weight) False = neg/(pos*2)
    '''
    # calculating average weight for class imbalence
    if not os.path.exists(dir):
      dir = os.path.expanduser(dir)

    all_weights = []
    dir_terms = os.listdir(dir)
    threshold = 124 
    for filename in dir_terms:
      if filename.endswith(mask_suffix):
          mask_path = os.path.join(dir, filename)
          cht_region_path = mask_path.replace("_seg.npy", "_mask.png") # needed for hspc
          if mask_type == "tail":
              mask = Image.open(mask_path).convert("L")
              mask_array = np.array(mask)
              mask_np_binary = (mask_array > threshold).astype(np.uint8)
              pos_pixels = np.count_nonzero(mask_np_binary)
              neg_pixels = (np.size(mask_np_binary))-pos_pixels
          elif mask_type == "hspc" and os.path.exists(cht_region_path):
              cht = Image.open(cht_region_path).convert("L")
              cht_array = np.array(cht)
              cht_np_binary = (cht_array > 0).astype(np.uint8)
              hspc_np = np.load(mask_path, allow_pickle=True)
              hspc_np_binary = (hspc_np > 0).astype(int)
              pos_pixels = np.count_nonzero(hspc_np_binary)
              neg_pixels = np.count_nonzero(cht_np_binary)-pos_pixels
          elif mask_type == "hspc" and not os.path.exists(cht_region_path):
              hspc_np = np.load(mask_path, allow_pickle=True)
              hspc_np_binary = (hspc_np > 0).astype(int)
              pos_pixels = np.count_nonzero(hspc_np_binary)
              neg_pixels = (np.size(hspc_np_binary))-pos_pixels
          else:
              raise ValueError('mask_type: {mask_type} must be either "tail" or "hspc"')
          if pos_pixels == 0:
              print(f"Warning: no positive pixels in {filename}")
              continue
          all_weights.append(neg_pixels/(pos_pixels*2))
          
    if all_weights:
        if squareroot:
            chosen_weight = sqrt(sum(all_weights) / len(all_weights))
            print(f"The weight of the is Sqrt(Neg/(Pos*2)) or {chosen_weight}")
        if not squareroot:
            chosen_weight = sum(all_weights) / len(all_weights)
            print(f"The weight of the is Neg/(Pos*2) or {chosen_weight}")
    else:
        print("No valid masks found — using pos_weight = 1")
        chosen_weight = float(1)
        
    return(chosen_weight)    

def calc_average_cell_diameter(dir, simp_npy = True, cell_ext = "_seg.npy"):
    '''
    Computes the average diameter of cell for given directory
    
    args:
      directory (where all training images/masks are)
      mask_type (str): hspc or tail -- semantic segmenation ROI
      sqrt (take square-root of pos_weight) False = neg/(pos*2)
    '''
    # calculating average weight for class imbalence
    if not os.path.exists(dir):
        dir = os.path.expanduser(dir)
    
    all_feret_diams = []
    dir_terms = os.listdir(dir)
    threshold = 124 
    for filename in dir_terms:
      if filename.endswith(cell_ext):
          seg_npy_path = os.path.join(dir, filename)
          cell_seg = np.load(seg_npy_path, allow_pickle=True)
          if not simp_npy:
              cell_seg = cell_seg.item()
              cell_seg = cell_seg["masks"].item()
          rp_cellseg = regionprops(cell_seg)
          for r in rp_cellseg:
              all_feret_diams.append(r.feret_diameter_max) 
    sd_feret = stdev(all_feret_diams)
    avg_feret = sum(all_feret_diams) / len(all_feret_diams)
    print(f"Average cell max feret diameter: {avg_feret} sd: {sd_feret}")
    
    return(float(avg_feret))
    

  
### adapted from  https://github.com/robomorelli/cell_counting_yellow/blob/master/utils.py
def make_and_save_weights(dir,  
                          simp_npy = True, 
                          sigma=4.1, 
                          maximum=7, 
                          print_img=False, 
                          cell_ext = "_seg.npy", 
                          new_ext = "_weight.npy"):
    if not os.path.exists(dir):
      dir = os.path.expanduser(dir)

    all_weights = []
    dir_terms = os.listdir(dir)

    for filename in dir_terms:
          seg_npy_path = os.path.join(dir, filename)
          weight_npy_path = seg_npy_path.replace(cell_ext, new_ext)
          if filename.endswith(cell_ext) and not os.path.exists(weight_npy_path):
              cell_seg = np.load(seg_npy_path, allow_pickle=True)
              if not simp_npy:
                  cell_seg = cell_seg.item()
                  cell_seg = cell_seg["masks"].item()
              ## start of "math" for creating these weight maps 
              if np.max(cell_seg) < 1:
                  rescale_mask = np.ones((cell_seg.shape[0], cell_seg.shape[1]), dtype = np.float32)
              else:
                  hspcs_binary = (cell_seg > 0).astype(int)
                  hspcs_mask, _, _ = relabel_sequential(cell_seg) ## b/c crops may not be sequential
                  hspcs_objs = find_objects(hspcs_mask)
                  
                  ## creating areas where appropiate to have weights greater than 1 
                  hspcs_inv = cv2.bitwise_not(hspcs_binary)
                  hspcs_surround = dilation(hspcs_binary, footprint_rectangle((20, 20)))
                  hspcs_ring = cv2.bitwise_and(hspcs_inv, hspcs_surround)
                  hspcs_ring = hspcs_ring.astype(np.uint8)
                
                  ## storage for weights 
                  weighted_mask = np.zeros((hspcs_mask.shape[0], hspcs_mask.shape[1]), dtype = np.float32)
                
                  for idx,obj in enumerate(hspcs_objs):
                      if obj is None:
                          continue
                        
                      new_image = np.zeros_like(hspcs_mask)
                      new_image[obj[0].start:obj[0].stop,obj[1].start:obj[1].stop] = hspcs_binary[obj]
                
                      inverted = np.where(new_image == 0, 1, 0).astype(np.uint8)
                
                      distance = distance_transform_edt(inverted)
                      w = np.zeros((distance.shape[0],distance.shape[1]), dtype=np.float32)
                      w1 = np.zeros((distance.shape[0],distance.shape[1]), dtype=np.float32)
                
                      for i in range(distance.shape[0]):
                
                          for j in range(distance.shape[1]):
                
                              if distance[i, j] != 0:
                
                                  w[i, j] = 1.*np.exp((-1 * (distance[i,j]) ** 2) / (2 * (sigma ** 2)))
                
                              else:
                
                                  w[i, j] = 1
                
                          ## only weights in areas close to cells -- but not in ROIs
                          weighted_mask = cv2.add(weighted_mask, w, mask = hspcs_ring)
                
                  # range is 1-max 
                  full_weight_mask = np.clip(weighted_mask, 1, weighted_mask.max())
                
                  norm_weight_mask = (full_weight_mask - full_weight_mask.min()) / (full_weight_mask.max() - full_weight_mask.min())
                  ## creating file mask where heighest value is heighest value of pos weight
                  rescale_mask = (norm_weight_mask)*(maximum - 1) + 1
                  rescale_mask[hspcs_binary == 1] = maximum
                  ## saving mask as 2d np(float32) array 
                  rescale_mask = rescale_mask.astype(np.float32)
                  np.save(weight_npy_path, rescale_mask)
      
                  if print_img:
                      plt.imshow(rescale_mask, cmap='plasma')
                      plt.show()
          
dir = ("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/wgt_stch_hspcs_patch")

chosen_weight = compute_pos_weight(dir, mask_type = "hspc", mask_suffix = "_seg.npy", squareroot = True)
cell_diam =  calc_average_cell_diameter(dir, simp_npy = True, cell_ext = "_seg.npy")

make_and_save_weights(dir,
                      simp_npy = True,
                      sigma=cell_diam,
                      maximum=chosen_weight,
                      print_img=True,
                      cell_ext = "_seg.npy",
                      new_ext = "_weight.npy")
                      

