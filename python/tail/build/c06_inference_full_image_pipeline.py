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

root_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/testing_cht_no_masks") 
model_path = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_30_2025_full_img_cs_patches_weight_ckpt.pth")

patch_height = 128
patch_height, cfd = img_proc.dir_image_proc_cht(root_dir = root_dir,
                            cht_train_dir = os.path.join(root_dir, "crop_and_rotated"),
                            patch_dir =  os.path.join(root_dir, "patches"),
                            patch_height = patch_height,
                            cht_final_dim = None,
                            print_img = False)

unf.run_unet(model_path = model_path,
              root_dir = os.path.join(root_dir, "patches"),
              output_path = root_dir,
              aug_type = 'original',
              rgb_to_grey='stdgreyconv',
              batch_size = 16,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "tail",
              implementation = "Unet",
              save_prob_maps = True)

img_proc.assemble_probs_per_dir(image_dir = os.path.join(root_dir, "crop_and_rotated"), 
                                patch_dir = os.path.join(root_dir, "patches"), 
                                cht_final_dim = cfd,
                                validation = False)


