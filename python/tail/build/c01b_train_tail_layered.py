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

## json to png conv for masks 
# new_stitch_10x_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024/40x_stitched_edited_images")
# prp.gen_all_labelme(new_stitch_10x_dir)

## root directories
# one contains 10x stitches images -- the other chem screen images
# goal is to create tail model corsely trained on stitched 10x and then "fine-tune" on chem screen images
stitched_10x_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations')
chem_screen_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root')

# model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
# where csv -- metrics will be saved
output_path = model_dir

# directory for both train_test splits 
stitched_10x_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/stitched_10x_temp_split')
chem_screen_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_split')
# creating pngs for .json where black=bg 1(255,255,255)=ROI (CHT region)




# prp.png_train_test_part(stitched_10x_dir, stitched_10x_new, perc_test = 0.2)
# prp.png_train_test_part(chem_screen_dir, chem_screen_new, perc_test = 0.2)


# tenx_model_path = unf.train_unet(stitched_10x_new,
#                model_dir,
#                output_path,
#                aug_type='just_rotation',
#                rgb_to_grey='stdgreyconv',
#                train_aug_multiply = 5,
#                batch_size = 16,
#                learning_rate = 3e-4,
#                epochs = 100,
#                fract_cell_threshold=0.7,
#                needs_interpol = False,
#                mask_type = "tail",
#                weighted_BCEWithLogitsLoss = True, 
#                starting_model = None, 
#                number_non_improve = 10)
tenx_model_path = "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_just_rotation_07_08_2025_stitched_10x_temp_split_withweights_ckpt.pth"
unf.train_unet(chem_screen_new,
               model_dir,
               output_path,
               aug_type='original',
               rgb_to_grey='stdgreyconv',
               train_aug_multiply = 5,
               batch_size = 16,
               learning_rate = 3e-4,
               epochs = 100,
               fract_cell_threshold=0.7,
               needs_interpol = False,
               mask_type = "tail",
               weighted_BCEWithLogitsLoss = True,
               starting_model = tenx_model_path,
               number_non_improve = 10)

