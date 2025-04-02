import copy
import sys
import os
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
import pandas as pd
import cv2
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

# model name -- should end with .pth
model_name = 'stdgreyconv_original_04_02_2025_ckpt.pth'

# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# new image directory for gfp images !!
gfp_root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx_wnt3a_26april19_tail_annotation')
gfp_new_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/gfp_train_test_split')

# directory for chem_screen images
chem_screen_root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_all_label_images')
chem_screen_new_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images')
## creating pngs for .json where black=bg 1(255,255,255)=ROI (CHT region)


## json to png conv for masks 
prp.gen_all_labelme(gfp_root_dir)
prp.gen_all_labelme(chem_screen_root_dir)

## all images should be test images 
prp.png_train_test_part(gfp_root_dir, gfp_new_dir, perc_test = 1.0)
prp.png_train_test_part(chem_screen_root_dir, chem_screen_new_dir, perc_test = 1.0)

unf.test_unet(
  model_dir = model_dir,
  model_name = model_name,
  root_dir = gfp_new_dir,
  output_path = output_path,
  batch_size = int(1),
  perc_threshold = float(0.7))
  
unf.test_unet(
  model_dir = model_dir,
  model_name = model_name,
  root_dir = chem_screen_new_dir,
  output_path = output_path,
  batch_size = int(1),
  perc_threshold = float(0.7))

