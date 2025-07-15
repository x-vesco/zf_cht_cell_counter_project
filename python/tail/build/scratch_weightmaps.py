import copy
import os
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import polars as pl
import torch.nn.functional as F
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


## realated to instance segmentation 
from scipy import ndimage as ndi
from skimage.segmentation import watershed, relabel_sequential
from skimage.feature import peak_local_max
from scipy.ndimage import find_objects, center_of_mass, mean, distance_transform_edt, label
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects, dilation, footprint_rectangle
from cellpose import io, metrics, dynamics

## loading in TailDataset
from a03_unet_functions import make_weights

seg_npy_path = os.path.expanduser('/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_hspcs_patch_split/test/C6_3.333333uM_ibrutinib_20x_10122024_red_p6_seg.npy')

hspcs_mask = np.load(seg_npy_path, allow_pickle = True)

sigma = 4
maximum=5
print_img = True


def make_weights(hspcs_mask,  sigma = 3, maximum=5, print_img=False):
    
    if np.max(hspcs_mask) < 1:
      full_weight_mask = np.ones((hspcs_mask.shape[0], hspcs_mask.shape[1]), dtype = np.float32)
    else:
      hspcs_binary = (hspcs_mask > 0).astype(int)
      hspcs_mask, _, _ = relabel_sequential(hspcs_mask) ## b/c crops may not be sequential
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
      
      if print_img:
          plt.imshow(rescale_mask, cmap='plasma')
          plt.show()
          
    return(rescale_mask)

weight_map =  make_weights(hspcs_mask,  sigma = 5, maximum=5, print_img=True)

