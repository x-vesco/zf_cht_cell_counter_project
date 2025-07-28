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
base_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images')
model_name = ("stdgreyconv_original_07_24_2025_wgt_cs_hspcs_patch_split_weight_ckpt.pth")
comb_dir_name = ("wgt_stch_hspcs_patch_split")
model_path = os.path.join(base_dir, "output", model_name)
aug_type = "original"
rgb_to_grey = "stdgreyconv"

  ## model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
  ## where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

  ## directories for ground truth labels
chem_screen_gt_masks = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/testing_cht_testing')

  ## directories for intermediate rotated/cropped full fish images
chem_screen_cht_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/full_img_cs_rot_crop')

 ## directories for created patches
chem_screen_hspcs_patches = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/full_img_cs_patches')

 ## creating overlapping CHT patches in patch_dir
csph, fd = img_proc.dir_image_proc_cht(root_dir = chem_screen_gt_masks,
                                               cht_train_dir = chem_screen_cht_dir,
                                               patch_dir = chem_screen_hspcs_patches,
                                               patch_height = None,
                                               print_img = False)


 ## directory for both train_test splits
chem_screen_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/full_img_cs_patches_split')

 ## creating pngs for .json where black=bg 1(255,255,255)=ROI (CHT region)
prp.png_train_test_part(chem_screen_hspcs_patches, chem_screen_new, perc_test = 1.0)

unf.test_unet(model_path = model_path,
              root_dir = chem_screen_new,
              output_path = output_path,
              aug_type = aug_type,
              rgb_to_grey= rgb_to_grey,
              batch_size = 16,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "hspc",
              weighted_BCEWithLogitsLoss = True,
              starting_model = None,
              number_non_improve = 10,
              implementation = "Unet")

img_proc.assemble_probs_per_dir(image_dir = os.path.join(chem_screen_cht_dir), 
                                patch_dir = os.path.join(chem_screen_new, "test"), 
                                cht_final_dim = fd)
              


