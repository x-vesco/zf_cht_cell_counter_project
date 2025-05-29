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
import python.tail.build.a01_img_mask_preproc as prp
import python.tail.build.a02_dataset_transformations as tfm
import python.tail.build.a03_unet_functions as unf

# root directory
root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations')
# model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')


# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# new image directory for gfp images !!
# gfp_root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx_wnt3a_26april19_tail_annotation')
# gfp_new_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/gfp_train_test_split')

# directory for chem_screen images
chem_screen_root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root')
chem_screen_new_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images')
## creating pngs for .json where black=bg 1(255,255,255)=ROI (CHT region)


## json to png conv for masks 
## prp.gen_all_labelme(gfp_root_dir)
prp.gen_all_labelme(chem_screen_root_dir)

## all images should be test images 
## prp.png_train_test_part(gfp_root_dir, gfp_new_dir, perc_test = 1.0)
prp.png_train_test_part(chem_screen_root_dir, chem_screen_new_dir, perc_test = 0.2)

unf.train_unet(chem_screen_new_dir,
               model_dir,
               output_path,
               aug_type='original',
               rgb_to_grey='rgb',
               train_aug_multiply = 5,
               batch_size = 8,
               learning_rate = 3e-4,
               epochs = 40,
               fract_cell_threshold=0.7,
               needs_interpol = False, 
               mask_type = "tail",
               weighted_BCEWithLogitsLoss = True)



