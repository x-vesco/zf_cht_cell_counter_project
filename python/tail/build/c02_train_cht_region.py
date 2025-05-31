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

# model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')


# directory for chem_screen images
cht_screen_root = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_images_rotated_padded_by_predictions')
cht_screen_new_root = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_images_temp_train_test')
## creating pngs for .json where black=bg 1(255,255,255)=ROI (CHT region)


## all images should be test images 
## prp.png_train_test_part(gfp_root_dir, gfp_new_dir, perc_test = 1.0)
prp.png_train_test_part(cht_screen_root, cht_screen_new_root, perc_test = 0.2)

unf.train_unet(cht_screen_new_root,
               model_dir,
               output_path,
               aug_type='original',
               rgb_to_grey='rgb',
               train_aug_multiply = 5,
               batch_size = 8,
               learning_rate = 3e-4,
               epochs = 50,
               fract_cell_threshold=0.7,
               needs_interpol = False, 
               mask_type = "hspc",
               weighted_BCEWithLogitsLoss = True)



