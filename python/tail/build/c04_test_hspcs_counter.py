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

## our functions
import a03_unet_functions as unf
import a04_utils as utils

model_name = ("stdgreyconv_original_07_24_2025_wgt_stch_hspcs_patch_split_weight_ckpt.pth")
comb_dir_name = ("wgt_stch_hspcs_patch_split")
base_dir = ("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images")
model_path = os.path.join(base_dir, "output", model_name)
root_dir = os.path.join(base_dir, comb_dir_name)
output_path = os.path.join(base_dir, "output", "testing")
aug_type = "original"
rgb_to_grey = "stdgreyconv"

unf.test_unet(model_path = model_path,
              root_dir = root_dir,  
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
