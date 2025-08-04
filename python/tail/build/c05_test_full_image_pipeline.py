import copy
import sys
import os
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from numpy import linalg as LA
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from tqdm import tqdm
import polars as pl

## loading in all functions to complete pipeline
import a01_img_mask_preproc as prp
import a02_dataset_transformations as tfm
import a03_unet_functions as unf
import image_proc_for_cht_seg as img_proc

aug_type = "original"
rgb_to_grey = "stdgreyconv"

  ## model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

gt_masks = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations')
 
  ## base path -- where everything will delineate from 
base_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_10x_no_resize')

  ## where csv -- metrics will be saved
output_path = os.path.join(base_path, "output")
os.makedirs(output_path, exist_ok = True)

#  ## splitting early so validation images are "full-size images"
# prp.png_train_test_part(gt_masks,
#                       os.path.join(base_path, "full_img_split"),
#                       perc_test = 0.1,
#                       perc_val = 0.1)
# 
#  ## creating overlapping CHT patches in patch_dir
# names = ["train", "test", "validation"]

ph = 128
cfd = 640 

# for n in names:
#     print(f"Processing: {n}")
#     print(f"Input patch_height={ph}, cht_final_dim={cfd}")
#     ph, cfd = img_proc.dir_image_proc_cht(root_dir =  os.path.join(base_path, "full_img_split", n),
#                                                        cht_train_dir = os.path.join(base_path, "crop_and_rotated", n),
#                                                        patch_dir =  os.path.join(base_path, "patches", n),
#                                                        patch_height = ph,
#                                                        cht_final_dim = cfd,
#                                                        print_img = False, 
#                                                        rotation_marigin = 10)

# new_model_path=unf.train_unet(root_dir = os.path.join(base_path, "patches"),
#                 model_path = model_dir,
#                 output_path = output_path,
#                 aug_type=aug_type,
#                 rgb_to_grey=rgb_to_grey,
#                 train_aug_multiply = 3,
#                 batch_size = 32,
#                 learning_rate = 3e-4,
#                 epochs = 100,
#                 fract_cell_threshold=0.7,
#                 needs_interpol = False,
#                 mask_type = "hspc",
#                 weighted_BCEWithLogitsLoss = True,
#                 starting_model = None,
#                 number_non_improve = 5)

new_model_path = '/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_10x_no_resize/output/stdgreyconv_original_08_04_2025_patches_weight_ckpt.pth'
if not os.path.exists(new_model_path):
  new_model_path = os.path.expanduser(new_model_path)

unf.run_unet(model_path = new_model_path,
              root_dir = os.path.join(base_path, "patches", "validation"),
              output_path = os.path.join(base_path, "output"),
              aug_type = aug_type,
              rgb_to_grey=rgb_to_grey,
              batch_size = 16,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "hspc",
              implementation = "Unet",
              save_prob_maps = True)

img_proc.assemble_probs_per_dir(image_dir =  os.path.join(base_path, "crop_and_rotated", "validation"), 
                                patch_dir =  os.path.join(base_path, "patches", "validation"), 
                                cht_final_dim = cfd,
                                validation = True)


