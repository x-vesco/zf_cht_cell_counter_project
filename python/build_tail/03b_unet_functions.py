import copy
import os
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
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

## ALL THESE FUNCTIONS ARE FROM https://medium.com/@fernandopalominocobo/mastering-u-net-a-step-by-step-guide-to-segmentation-from-scratch-with-pytorch-6a17c5916114
## NOTHING WAS CHANGED -- MAY NEED TO REVISIT

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_op = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv_op(x)
    

class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        down = self.conv(x)
        p = self.pool(down)

        return down, p
    
class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels//2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x1, x2], 1)
        return self.conv(x)
    
class UNet(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.down_convolution_1 = DownSample(in_channels, 64)
        self.down_convolution_2 = DownSample(64, 128)
        self.down_convolution_3 = DownSample(128, 256)
        self.down_convolution_4 = DownSample(256, 512)

        self.bottle_neck = DoubleConv(512, 1024)

        self.up_convolution_1 = UpSample(1024, 512)
        self.up_convolution_2 = UpSample(512, 256)
        self.up_convolution_3 = UpSample(256, 128)
        self.up_convolution_4 = UpSample(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):
        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)
        down_4, p4 = self.down_convolution_4(p3)

        b = self.bottle_neck(p4)

        up_1 = self.up_convolution_1(b, down_4)
        up_2 = self.up_convolution_2(up_1, down_3)
        up_3 = self.up_convolution_3(up_2, down_2)
        up_4 = self.up_convolution_4(up_3, down_1)

        out = self.out(up_4)
        return out

## function for dice coefficent 
def dice_coefficient(prediction, target, epsilon=1e-07):
    prediction_copy = prediction.clone()

    prediction_copy[prediction_copy < 0] = 0
    prediction_copy[prediction_copy > 0] = 1

    intersection = abs(torch.sum(prediction_copy * target))
    union = abs(torch.sum(prediction_copy) + torch.sum(target))
    dice = (2. * intersection + epsilon) / (union + epsilon)
    
    return dice
import numpy as np
import os
import cv2
import torch

def compute_detected_cell_percentage(mask, image_path, aug_cushions, perc_threshold = 0.7):
    """
    Computes the % of cells in "_seg.npy" file that meet IoU threshold
    Note: "seg_npy needs to be in same folder as those that created DatSet
    Args:
        mask: (as loaded by dataloader)
        image_path: (str) path of images -- passed thorugh dataloader
        aug_cushions(touple of 2 floats): tuple (top_cushion,bottom_cushion) for 460->640 image height
        perc_threshold (float): Percentage of cell in mask threshold for counting cell as detected in CHT
    Returns:
    detect_percentage (float): the % of detected cells at threshold for mask
    """
    def cell_overlap(cell_mask, mask_pred):
        if cell_mask.shape == mask_pred.shape: 
            intersection = np.sum(np.logical_and(mask_pred, cell_mask)) ## intersection of binary 1s overlap
            pred_size = np.sum(cell_mask) # number of 1s in cell mask
            return intersection / pred_size if pred_size > 0 else 0 

    pred_mask = mask.cpu().detach().squeeze().numpy()
    pred_mask = (pred_mask > 0).astype(int)

    seg_npy_path = str(image_path).replace(".png", "_seg.npy")


    if os.path.exists(seg_npy_path):
        seg_mask = np.load(seg_npy_path, allow_pickle=True)
        seg_mask = seg_mask.item()
        seg_mask_flat = seg_mask['masks']
        seg_mask_resize = np.pad(seg_mask_flat, ((aug_cushions[0], aug_cushions[1]), (0, 0)), mode='constant', constant_values=0)

        max_cell = max(seg_mask_resize.max(), 1)

        detected_cells = 0

        for i in range(1, max_cell):
            cell_mask = np.array(seg_mask_resize == i, dtype=int) ## binary mask
            percentage_cell = cell_overlap(cell_mask, pred_mask)
            if percentage_cell >= perc_threshold:
                detected_cells += 1

        detect_percentage = (detected_cells/max_cell)*100 
        return detect_percentage 
    else:
        print(f"No seg_npy file for{image_path}")
                

