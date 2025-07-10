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

# model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

## json to png conv for masks 
# new_stitch_10x_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024/40x_stitched_edited_images")
# prp.gen_all_labelme(new_stitch_10x_dir)

## directories for ground truth labels 
# stitched_10x_gt_masks = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations')
# chem_screen_gt_masks = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root')
# 
# ## directories for intermediate rotated/cropped full fish images
# stitched_10x_cht_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/stitched_10x_cht_rot_crop')
# chem_screen_cht_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_cht_rot_crop')
# 
# ## directories for created patches 
# # one contains 10x stitches images -- the other chem screen images
# # goal is to create tail model corsely trained on stitched 10x and then "fine-tune" on chem screen images
# stitched_10x_hspcs_patches = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/stitched_10x_hspc_patches')
# chem_screen_hspcs_patches = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_hspc_patches')
# 
# ## creating overlapping CHT patches in patch_dir 
# csph = img_proc.dir_image_proc_cht(root_dir = chem_screen_gt_masks,
#                                               cht_train_dir = chem_screen_cht_dir,
#                                               patch_dir = chem_screen_hspcs_patches,
#                                               patch_height = None,
#                                               print_img = False)
# 
# ## using that found patch height to create patches on stitched images
# img_proc.dir_image_proc_cht(root_dir = stitched_10x_gt_masks,
#                             cht_train_dir = stitched_10x_cht_dir,
#                             patch_dir = stitched_10x_hspcs_patches,
#                             patch_height = csph,
#                             print_img = False)


# directory for both train_test splits
stitched_10x_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/stitched_10x_hspcs_patch_split')
chem_screen_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_hspcs_patch_split')
# creating pngs for .json where black=bg 1(255,255,255)=ROI (CHT region

# prp.png_train_test_part(stitched_10x_hspcs_patches, stitched_10x_new, perc_test = 0.2)
# prp.png_train_test_part(chem_screen_hspcs_patches, chem_screen_new, perc_test = 0.2)


tenx_model_path = unf.train_unet(root_dir = stitched_10x_new,
               model_path = model_dir,
               output_path = output_path,
               aug_type='original_hspcs',
               rgb_to_grey='stdgreyconv',
               train_aug_multiply = 3,
               batch_size = 32,
               learning_rate = 3e-4,
               epochs = 100,
               fract_cell_threshold=0.7,
               needs_interpol = False,
               mask_type = "hspc",
               weighted_BCEWithLogitsLoss = True,
               starting_model = None,
               number_non_improve = 10)

if not os.path.exists(tenx_model_path):
  tenx_model_path = os.path.expanduser(tenx_model_path)


## lower learning rate to retain old image weights 
unf.train_unet(root_dir = chem_screen_new,
               model_path = model_dir,
               output_path = output_path,
               aug_type='original_hspcs',
               rgb_to_grey='stdgreyconv',
               train_aug_multiply = 3,
               batch_size = 32,
               learning_rate = 5e-5,
               epochs = 100,
               fract_cell_threshold=0.7,
               needs_interpol = False,
               mask_type = "hspc",
               weighted_BCEWithLogitsLoss = True,
               starting_model = tenx_model_path,
               number_non_improve = 20)

