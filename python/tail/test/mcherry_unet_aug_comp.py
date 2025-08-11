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

# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# where model state directory will be saved
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# new image directory with pngs and /train /test
new_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/train_test_split_test')

## creating pngs for .json where black=bg 1(255,255,255)=ROI (CHT region)
prp.gen_all_labelme(root_dir)

## creating new train and test directories w/ split
prp.png_train_test_part(root_dir, new_dir, perc_test = 0.2)

# unf.train_unet(new_dir,
#                model_dir,
#                output_path,
#                aug_type = "original",
#                rgb_to_grey = 'stdgreyconv',
#                train_aug_multiply = 5,
#                batch_size = 16,
#                learning_rate = 3e-4,
#                epochs = 20)

unf.train_unet(new_dir,
               model_dir,
               output_path,
               aug_type = "normalize_rotation",
               rgb_to_grey = 'stdgreyconv',
               train_aug_multiply = 5, 
               batch_size = 16,
               learning_rate = 3e-4,
               epochs = 20)
               



