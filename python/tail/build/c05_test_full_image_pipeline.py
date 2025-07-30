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
  ## where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

  ## directories for ground truth labels
chem_screen_gt_masks = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations')

  ## directories for intermediate rotated/cropped full fish images
chem_screen_split = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/stch_cht_split')
chem_screen_rot_crop = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/full_img_rot_crop_stch')

 ## directories for created patches
chem_screen_hspcs_patches = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/full_img_stch_patches')

 ## splitting early so validation images are "full-size images"
prp.png_train_test_part(chem_screen_gt_masks,
                      chem_screen_split,
                      perc_test = 0.1,
                      perc_val = 0.1)

 ## creating overlapping CHT patches in patch_dir
names = ["train", "test", "validation"]

cfd = None
ph = None
for n in names:
    print(f"Processing: {n}")
    print(f"Input patch_height={ph}, cht_final_dim={cfd}")
    ph, cfd = img_proc.dir_image_proc_cht(root_dir =  os.path.join(chem_screen_split, n),
                                                        cht_train_dir = os.path.join(chem_screen_rot_crop, n),
                                                        patch_dir =  os.path.join(chem_screen_hspcs_patches, n),
                                                        patch_height = ph,
                                                        cht_final_dim = cfd,
                                                        print_img = False)
                                                            
new_model_path=unf.train_unet(root_dir = chem_screen_hspcs_patches,
               model_path = model_dir,
               output_path = output_path,
               aug_type=aug_type,
               rgb_to_grey=rgb_to_grey,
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

if not os.path.exists(new_model_path):
  new_model_path = os.path.expanduser(new_model_path)                        

unf.test_unet(model_path = new_model_path,
              root_dir = os.path.join(chem_screen_hspcs_patches),
              output_path = output_path,
              aug_type = aug_type,
              rgb_to_grey = rgb_to_grey,
              batch_size = 16,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "hspc",
              weighted_BCEWithLogitsLoss = True,
              implementation = "Unet",
              cellprob_thresholds = [0.50],
              validation = True)

img_proc.assemble_probs_per_dir(image_dir = os.path.join(chem_screen_rot_crop, "validation"), 
                                patch_dir = os.path.join(chem_screen_hspcs_patches, "validation"), 
                                cht_final_dim = cfd)


