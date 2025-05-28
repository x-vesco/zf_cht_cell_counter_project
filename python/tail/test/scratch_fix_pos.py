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
from tqdm import tqdm
from datetime import datetime


## loading in TailDataset
from python.tail.build.a02_dataset_transformations import TailDataset


# device should be cuda 
device = "cuda" if torch.cuda.is_available() else "cpu"

root_dir = '/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images'

# calculating average weight for class imbalence
all_weights = []
train_dir = os.path.join(root_dir, "train")
train_dir_terms = os.listdir(train_dir)
threshold = 124 # 
for filename in train_dir_terms:
  if filename.endswith("_mask.png"):
      mask_path = os.path.join(train_dir, filename)
      mask = Image.open(mask_path).convert('L')
      mask_array = np.array(mask)
      binary_mask_array = (mask_array > threshold).astype(np.uint8)
      pos_pixels = np.count_nonzero(binary_mask_array)
      neg_pixels = (np.size(binary_mask_array))-pos_pixels
      print(f"Pos pixels {pos_pixels}")
      if pos_pixels == 0:
          print(f"Warning: no positive pixels in {filename}")
          continue
      all_weights.append(neg_pixels/(pos_pixels*2))
      
if all_weights:
    average_weight_val = sum(all_weights) / len(all_weights)
    average_weight_pos = torch.tensor([average_weight_val], dtype=torch.float32, device=device)
else:
    print("No valid masks found — using pos_weight = 1")
    average_weight_pos = torch.tensor([1.0], dtype=torch.float32, device=device)


    
