import copy
import os
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
from statistics import stdev
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import polars as pl
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
from numpy import linalg as LA
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from torchvision.transforms import Grayscale
from tqdm import tqdm
from datetime import datetime
import pandas as pd


## realated to instance segmentation 
from scipy import ndimage as ndi
from skimage.segmentation import watershed, relabel_sequential
from skimage.feature import peak_local_max
from skimage.color import rgb2gray
from scipy.ndimage import find_objects, center_of_mass, mean, distance_transform_edt, label
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects
from cellpose import io, metrics, dynamics

## loading in TailDataset
from a02_dataset_transformations import TailDataset
from a02_dataset_transformations import PatchInferenceDataset
from a02_dataset_transformations import TailInferenceDataset
import a04_utils as utils

## ALL THESE FUNCTIONS ARE FROM https://medium.com/@fernandopalominocobo/mastering-u-net-a-step-by-step-guide-to-segmentation-from-scratch-with-pytorch-6a17c5916114
##------------------------START OF SAID FUNCTIONS-------------------------------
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
    def __init__(self, in_channels, num_classes, rgb_to_grey: str):
        super().__init__()
        
        self.rgb_to_grey = rgb_to_grey
        # Handle the two grayscale modes:
        if self.rgb_to_grey == 'learn_grey':
            # Learned grayscale
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1)
            in_channels = 1  # after conversion, the network sees only 1 channel
        elif self.rgb_to_grey == 'stdgreyconv':
            # no learnable layer, but we will do a fixed grayscale in forward()
            in_channels = 1
            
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

        # If we have learned grayscale, pass through the learnable conv
        if self.rgb_to_grey == 'learn_grey':
            x = self.conv_rgb_fluid(x)
        # If we have standard grayscale, apply fixed 0.299, 0.587, 0.114
        elif self.rgb_to_grey == 'stdgreyconv':
           x = transforms.functional.rgb_to_grayscale(x,num_output_channels= int(1))
          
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
### small Unet -- maybe b/c ROIs are so small ####
class small_UNet(nn.Module):
    def __init__(self, in_channels, num_classes, rgb_to_grey: str):
        super().__init__()
        
        self.rgb_to_grey = rgb_to_grey
        # Handle the two grayscale modes:
        if self.rgb_to_grey == 'learn_grey':
            # Learned grayscale
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1)
            in_channels = 1  # after conversion, the network sees only 1 channel
        elif self.rgb_to_grey == 'stdgreyconv':
            # no learnable layer, but we will do a fixed grayscale in forward()
            in_channels = 1
            
        self.down_convolution_1 = DownSample(in_channels, 64)
        self.down_convolution_2 = DownSample(64, 128)
        self.down_convolution_3 = DownSample(128, 256)

        self.bottle_neck = DoubleConv(256, 512)

        self.up_convolution_1 = UpSample(512, 256)
        self.up_convolution_2 = UpSample(256, 128)
        self.up_convolution_3 = UpSample(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):

        # If we have learned grayscale, pass through the learnable conv
        if self.rgb_to_grey == 'learn_grey':
            x = self.conv_rgb_fluid(x)
        # If we have standard grayscale, apply fixed 0.299, 0.587, 0.114
        elif self.rgb_to_grey == 'stdgreyconv':
           x = transforms.functional.rgb_to_grayscale(x,num_output_channels= int(1))
          
        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)

        b = self.bottle_neck(p3)

        up_1 = self.up_convolution_1(b, down_3)
        up_2 = self.up_convolution_2(up_1, down_2)
        up_3 = self.up_convolution_3(up_2, down_1)
        
        out = self.out(up_3)
        return out

#### ----------------------------------------------------------------------#####
#### creating attention-U-Net based on this github directory linked below
#### https://github.com/LeeJunHyun/Image_Segmentation/blob/master/network.py
class Attention_block(nn.Module):
    def __init__(self,F_g,F_l,F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(F_int)
            )
        
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1,stride=1,padding=0,bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self,g,x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1+x1)
        psi = self.psi(psi)

        return x*psi

class AttentionUpSample(nn.Module):
    def __init__(self, in_channels, out_channels, F_int = None):
        super().__init__()
        if F_int is None:
              F_int = out_channels // 2 ## default in model attention gates
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.att = Attention_block(F_g=in_channels // 2, F_l=out_channels, F_int=F_int)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, g, x):
        g_up = self.up(g)
        x_att = self.att(g=g_up, x=x)
        x_cat = torch.cat([g_up, x_att], dim=1)
        return self.conv(x_cat)
      
class Attention_Unet(nn.Module):
    def __init__(self, in_channels, num_classes, rgb_to_grey: str):
        super().__init__()
        
        self.rgb_to_grey = rgb_to_grey
        # Handle the two grayscale modes:
        if self.rgb_to_grey == 'learn_grey':
            # Learned grayscale
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1)
            in_channels = 1  # after conversion, the network sees only 1 channel
        elif self.rgb_to_grey == 'stdgreyconv':
            # no learnable layer, but we will do a fixed grayscale in forward()
            in_channels = 1
            
        self.down_convolution_1 = DownSample(in_channels, 64)
        self.down_convolution_2 = DownSample(64, 128)
        self.down_convolution_3 = DownSample(128, 256)
        self.down_convolution_4 = DownSample(256, 512)

        self.bottle_neck = DoubleConv(512, 1024)

        self.up_att_convolution_1 = AttentionUpSample(1024, 512)
        self.up_att_convolution_2 = AttentionUpSample(512, 256)
        self.up_att_convolution_3 = AttentionUpSample(256, 128)
        self.up_att_convolution_4 = AttentionUpSample(128, 64)

        self.out = nn.Conv2d(in_channels=64, out_channels=num_classes, kernel_size=1)

    def forward(self, x):

        # If we have learned grayscale, pass through the learnable conv
        if self.rgb_to_grey == 'learn_grey':
            x = self.conv_rgb_fluid(x)
        # If we have standard grayscale, apply fixed 0.299, 0.587, 0.114
        elif self.rgb_to_grey == 'stdgreyconv':
           x = transforms.functional.rgb_to_grayscale(x,num_output_channels= int(1))
          
        down_1, p1 = self.down_convolution_1(x)
        down_2, p2 = self.down_convolution_2(p1)
        down_3, p3 = self.down_convolution_3(p2)
        down_4, p4 = self.down_convolution_4(p3)

        b = self.bottle_neck(p4)

        up_1 = self.up_att_convolution_1(b, down_4)
        up_2 = self.up_att_convolution_2(up_1, down_3)
        up_3 = self.up_att_convolution_3(up_2, down_2)
        up_4 = self.up_att_convolution_4(up_3, down_1)

        out = self.out(up_4)
        return out
      
## NOW FOR R2U-Net ### code is all from above directory
class conv_block(nn.Module):
    def __init__(self,ch_in,ch_out):
        super(conv_block,self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )


    def forward(self,x):
        x = self.conv(x)
        return x

class up_conv(nn.Module):
    def __init__(self,ch_in,ch_out):
        super(up_conv,self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(ch_in,ch_out,kernel_size=3,stride=1,padding=1,bias=True),
		    nn.BatchNorm2d(ch_out),
			nn.ReLU(inplace=True)
        )

    def forward(self,x):
        x = self.up(x)
        return x

class Recurrent_block(nn.Module):
    def __init__(self,ch_out,t=2):
        super(Recurrent_block,self).__init__()
        self.t = t
        self.ch_out = ch_out
        self.conv = nn.Sequential(
            nn.Conv2d(ch_out,ch_out,kernel_size=3,stride=1,padding=1,bias=True),
		    nn.BatchNorm2d(ch_out),
			nn.ReLU(inplace=True)
        )

    def forward(self,x):
        for i in range(self.t):

            if i==0:
                x1 = self.conv(x)
            
            x1 = self.conv(x+x1)
        return x1
        
class RRCNN_block(nn.Module):
    def __init__(self,ch_in,ch_out,t=2):
        super(RRCNN_block,self).__init__()
        self.RCNN = nn.Sequential(
            Recurrent_block(ch_out,t=t),
            Recurrent_block(ch_out,t=t)
        )
        self.Conv_1x1 = nn.Conv2d(ch_in,ch_out,kernel_size=1,stride=1,padding=0)

    def forward(self,x):
        x = self.Conv_1x1(x)
        x1 = self.RCNN(x)
        return x+x1


class single_conv(nn.Module):
    def __init__(self,ch_in,ch_out):
        super(single_conv,self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3,stride=1,padding=1,bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self,x):
        x = self.conv(x)
        return x
      
class R2U_Net(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, t=2, rgb_to_grey=str):
        super().__init__()
        
        self.Maxpool = nn.MaxPool2d(kernel_size=2,stride=2)
        self.Upsample = nn.Upsample(scale_factor=2)
        
        self.rgb_to_grey = rgb_to_grey
        # Handle the two grayscale modes:
        if self.rgb_to_grey == 'learn_grey':
            # Learned grayscale
            self.conv_rgb_fluid = nn.Conv2d(3, 1, kernel_size=1)
            in_channels = 1  # after conversion, the network sees only 1 channel
        elif self.rgb_to_grey == 'stdgreyconv':
            # no learnable layer, but we will do a fixed grayscale in forward()
            in_channels = 1

        self.RRCNN1 = RRCNN_block(ch_in=in_channels, ch_out=64,t=t)

        self.RRCNN2 = RRCNN_block(ch_in=64,ch_out=128,t=t)
        
        self.RRCNN3 = RRCNN_block(ch_in=128,ch_out=256,t=t)
        
        self.RRCNN4 = RRCNN_block(ch_in=256,ch_out=512,t=t)
        
        self.RRCNN5 = RRCNN_block(ch_in=512,ch_out=1024,t=t)
        

        self.Up5 = up_conv(ch_in=1024,ch_out=512)
        self.Up_RRCNN5 = RRCNN_block(ch_in=1024, ch_out=512,t=t)
        
        self.Up4 = up_conv(ch_in=512,ch_out=256)
        self.Up_RRCNN4 = RRCNN_block(ch_in=512, ch_out=256,t=t)
        
        self.Up3 = up_conv(ch_in=256,ch_out=128)
        self.Up_RRCNN3 = RRCNN_block(ch_in=256, ch_out=128,t=t)
        
        self.Up2 = up_conv(ch_in=128,ch_out=64)
        self.Up_RRCNN2 = RRCNN_block(ch_in=128, ch_out=64,t=t)

        self.Conv_1x1 = nn.Conv2d(64,out_channels,kernel_size=1,stride=1,padding=0)


    def forward(self,x):
        
        # If we have learned grayscale, pass through the learnable conv
        if self.rgb_to_grey == 'learn_grey':
            x = self.conv_rgb_fluid(x)
        # If we have standard grayscale, apply fixed 0.299, 0.587, 0.114
        elif self.rgb_to_grey == 'stdgreyconv':
           x = transforms.functional.rgb_to_grayscale(x,num_output_channels=int(1))

        # encoding path
        x1 = self.RRCNN1(x)

        x2 = self.Maxpool(x1)
        x2 = self.RRCNN2(x2)
        
        x3 = self.Maxpool(x2)
        x3 = self.RRCNN3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.RRCNN4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.RRCNN5(x5)

        # decoding + concat path
        d5 = self.Up5(x5)
        d5 = torch.cat((x4,d5),dim=1)
        d5 = self.Up_RRCNN5(d5)
        
        d4 = self.Up4(d5)
        d4 = torch.cat((x3,d4),dim=1)
        d4 = self.Up_RRCNN4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((x2,d3),dim=1)
        d3 = self.Up_RRCNN3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((x1,d2),dim=1)
        d2 = self.Up_RRCNN2(d2)

        d1 = self.Conv_1x1(d2)

        return d1

###-------------------------------------------------------------------------####


## function for dice coefficent 
def dice_coefficient(prediction, target, epsilon=1e-07):
    prediction_copy = prediction.clone()
    prediction_copy[prediction_copy < 0] = 0
    prediction_copy[prediction_copy > 0] = 1
    intersection = abs(torch.sum(prediction_copy * target))
    union = abs(torch.sum(prediction_copy) + torch.sum(target))
    dice = (2. * intersection + epsilon) / (union + epsilon)
    return dice

def check_sigmoid(x, threshold = 0.95):
    """
    Applies sigmoid only if input doesn't appear already sigmoid-transformed.
    args:
        x (np.ndarray or torch.Tensor): Input data.
        threshold (flt): Proportion of values in (0.01, 0.99) required to assume sigmoid was already applied.
        
    returns:
        sigmoid - transformed value if <threshold of values are b/w 0-1
            in original provided format
    """
    if isinstance(x, torch.Tensor): # tensor
        in_range = (x >= 0) & (x <= 1)
        if torch.all(in_range):
            prop_midrange = ((x > 0.01) & (x < 0.99)).float().mean()
            if prop_midrange > threshold:
                return x
        return F.sigmoid(x)
    elif isinstance(x, np.ndarray): # np array
        in_range = (x >= 0) & (x <= 1)
        if np.all(in_range):
            prop_midrange = np.mean((x > 0.01) & (x < 0.99))
            if prop_midrange > threshold:
                return x
        return 1 / (1 + np.exp(-x))
    else:
        raise TypeError("Input must be a torch.Tensor or numpy.ndarray")

def randomized_label_map(label_image: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Remap each non-zero label in `label_image` to a unique random value in [1, 255].
    Zeros remain zeros.
    args:
        label_image (np.ndarray): 2D array of integer labels.
        seed (int): RNG seed for reproducibility.
    returns:
        np.ndarray: Same img as `label_image` with remapped labels
    """
    unique_labels = np.unique(label_image)
    # exclude background=0
    labels_to_shuffle = unique_labels[unique_labels != 0]

    if len(labels_to_shuffle) > 255:
        raise ValueError(
            f"Too many labels ({len(labels_to_shuffle)}) to map uniquely into 1–255."
        )
    rng = np.random.default_rng(seed)
    # sample without replacement from 1..255
    new_values = rng.choice(
        np.arange(1, 256, dtype=np.uint8),
        size=len(labels_to_shuffle),
        replace=False
    )
    # build the remapping dict
    label_remap = {0: 0}
    label_remap.update(zip(labels_to_shuffle.tolist(), new_values.tolist()))

    # apply mapping
    remapped = np.vectorize(label_remap.get, otypes=[np.uint8])(label_image)
    return remapped
  
## function for instance segmenation approaches 
def compare_instance_seg(y_pred, 
                         img, 
                         mask, 
                         image_path, 
                         cht_binary, 
                         thresholds, 
                         epoch, 
                         train_test,
                         cellprob_thresholds,
                         med_cell_area = 9, 
                         ninety_five_perc_area = 14, 
                         save_prob_maps = False,
                         save_fps_dir = None):
    '''
    Args:
        y_pred (): binary segmentation probability map
        img (tensor): the original image 
        mask (tensor): ground-truth HSPC segmentation
        image_path (str): image's filepath
        cht_binary (): binary 1=cht, 0=bg
        thresholds (list of ints): I.O.U >= thresholds for metrics (ap, tp, fn, fp)
        epoch (int): epoch in training loop
        train_test (str): training or testing loop
        med_cell_area (flt): mean size of cells 
                              for training: calculated from true masks 
                              for testing:  taken from batch calculation
    Output:
        metrics_df (): metrics (ap, tp, fn, fp) in df by threshold and instance seg approach
            3 approaches: 1. cellpose compute_masks, 2. connected components, 3. cc + watershed formula
    '''
    
    all_metrics = [] ## where all dictionaries will be appended to
    if not cellprob_thresholds or mask is None:
        cellprob_thresholds = [0.5]
        
    if mask is not None:
        if train_test == "train":
            cell_areas = []
            for sigmask in mask:
                if isinstance(sigmask, torch.Tensor):
                    mask_np = sigmask.cpu().numpy()
                elif isinstance(sigmask, np.ndarray):
                    mask_np = sigmask
                mask_np, n_labels = label(mask_np)
                np_seg_props = regionprops(mask_np)
                for n in np_seg_props:
                      cell_areas.append(n.area)
            med_cell_area = np.median(cell_areas)
            ninety_five_perc_area = np.percentile(cell_areas, 95)
        else:
            med_cell_area = med_cell_area
            ninety_five_perc_area = ninety_five_perc_area
            
    # iteration
    if mask is not None and cht_binary is not None:
        iterator = zip(y_pred, img, mask, image_path, cht_binary)
    elif mask is None and cht_binary is not None:    
          iterator = zip(y_pred, img, image_path, cht_binary)
    else:
        iterator = zip(y_pred, img, image_path)
      

    # iterate
    for items in iterator:
        if mask is not None and cht_binary is not None:
            ypd, ig, mk, im_pth, cht_bin = items
        elif mask is None and cht_binary is not None:    
            ypd, ig, im_pth, cht_bin = items
            mk = None
        else:
            ypd, ig, im_pth = items
            mk = None
            cht_bin = None          
        ## img/mask vars must be np.arrays
        img_name = os.path.basename(im_pth)
            
        ## img/mask/cht_binary vars must be np.arrays
        if isinstance(ig, torch.Tensor):
            grayscale_transform = Grayscale(num_output_channels=1)
            img_grey = grayscale_transform(ig)
            img_np = img_grey.cpu().numpy()
        elif isinstance(ig, np.ndarray):
            img_np = rgb2gray(ig)
        else:
            raise TypeError("image type is {type(ig)} not np.ndarray or .Tensor")   
        
        if mk is not None:
            if isinstance(mk, torch.Tensor):
                mask_np = mk.cpu().numpy()
                mask_np = mask_np.squeeze()
            elif isinstance(mk, np.ndarray):
                mask_np = mk
                mask_np = mask_np.squeeze()
            else:
                raise TypeError("mask_np type is {type(mk)} not np.ndarray or .Tensor")   
                  ## since cropping -- need to relabel the crops
            if not np.issubdtype(mask_np.dtype, np.integer):
                mask_np = mask_np.astype(np.int32)
            mask_np, _, _ = relabel_sequential(mask_np)
  
        
        if cht_bin is not None:
            if isinstance(cht_bin, torch.Tensor):
                cht_binary_np = cht_bin.cpu().numpy()
            elif isinstance(cht_bin, np.ndarray):
                cht_binary_np = cht_bin
            else:
                raise TypeError("cht binary type is {type(cht_bin)} not np.ndarray or .Tensor")   
            
            if cht_binary_np.max() > 1:
                cht_binary_np = (cht_binary_np > 127).astype(np.uint8)
                cht_binary_np = cht_binary_np.squeeze()

        if isinstance(ypd, torch.Tensor):
            y_probs = check_sigmoid(ypd)
            y_probs = y_probs.detach().cpu().numpy()  ## cleaning up y_pred to be binary label
            y_probs = y_probs.squeeze()
        elif isinstance(ypd, np.ndarray):
            y_probs = ypd.squeeze()
        else:
            raise TypeError("y_probs map type is {type(ypd)} not np.ndarray or .Tensor")   
        
        if save_prob_maps:
            probs_path = im_pth.replace(".png","_probs.npy")
            np.save(probs_path, y_probs)

        ## squeeze so no (1,1024,1024)
        img_np = img_np.squeeze()
        
        if cht_bin is not None and y_probs.shape != cht_binary_np.shape:
            raise ValueError(f"predicted labels {y_probs.shape} and CHT masks {cht_binary_np.shape} must be same shape")
        
        ## make sure only predicted cells are in cht  
        for cell_prob in cellprob_thresholds:
            yb = (y_probs >= cell_prob).astype(np.uint8)
            if cht_bin is not None:
                yb = yb * cht_binary_np.astype(np.uint8)

            ## baseline connected components 
            cc_label = label(yb)
            cc_label_mask, n_cells = cc_label
            ## do not want cc_label_mask with many 1-pixel peaks
            cc_label_mask_no_smalls = remove_small_objects(cc_label_mask, min_size=4)
            cc_label_mask_seq, _, _ = relabel_sequential(cc_label_mask_no_smalls)
    
            # intensity-based peaks per component
            coords = peak_local_max(
                img_np,
                labels=cc_label_mask_seq, 
                threshold_rel = 0.3,
                min_distance=2, 
                num_peaks_per_label=5)
            
            # coords to marker image
            local_max = np.zeros_like(img_np, dtype=bool)
            local_max[tuple(coords.T)] = True
            markers = ndi.label(local_max)[0]
            
            # apply watershed (only inside mask)
            watershed_mask = watershed(-img_np, markers=markers, mask=yb)
            watershed_mask, _, _ = relabel_sequential(watershed_mask)

            ## make sure watershed mask inside ypd_cpy, which means only in cht_binary_np
            watershed_min = remove_small_objects(watershed_mask, min_size=4)
            watershed_min = watershed_min.astype(np.int32) * ((yb > 0).astype(np.int32))
            watershed_min, _, _ = relabel_sequential(watershed_min)

            fps_mask = utils.fps_whole_one_img(wshd_mask = watershed_min, 
                                              img_np = img_np,
                                              med_cell_area = med_cell_area, 
                                              ninety_five_perc_area= ninety_five_perc_area,
                                              niter = 20)
            if save_fps_dir is not None:                                         
                splatter_mask = randomized_label_map(fps_mask)
                dpi = 300  # or 600 if you like
                if isinstance(ig, torch.Tensor):
                    ig_col = ig.cpu().numpy()
                else:
                    ig_col = ig
                ig_col_float = ig_col / 255    

                #   2‐row figure
                fig, axes = plt.subplots(
                    nrows=2, ncols=1,
                    figsize=(6, 6),
                    dpi=dpi,
                    constrained_layout=True)
                    
                axes[0].imshow(splatter_mask, cmap='nipy_spectral', interpolation='nearest')
                axes[0].axis('off')
                axes[1].imshow(np.clip(ig_col_float, 0.0, 1.0), interpolation='nearest')
                axes[1].axis('off')
                save_path = os.path.join(save_fps_dir, f"{os.path.splitext(im_pth)[0]}_cellseg.png")
                print("Saving image to:", save_path)
                fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0)
                plt.close(fig)
                
            ## ADD WHEN FLOWS ARE ADDED TO TRAINING LOOP
            # recop_masks = dynamics.compute_masks(built_flows, seg_npy_flt, p=None, niter=2000, 
            # cellprob_threshold=0.1, flow_threshold=0.0, do_3D=False, min_size=2, 
            # max_size_fraction=0.1, device=torch.device("cpu"))
            
            if mk is None and cht_bin is None:
                fps_cellseg = regionprops(fps_mask)
                
                all_max_feret_diams = []
                all_min_ax_lens = []
                for f in fps_cellseg:
                    all_max_feret_diams.append(f.feret_diameter_max) 
                    all_min_ax_lens.append(f.minor_axis_length) ## approx lower minimum
                sd_max_feret = stdev(all_max_feret_diams) if len(all_max_feret_diams) > 1 else None
                sd_min_ax_len = stdev(all_min_ax_lens) if len(all_min_ax_lens) > 1 else None
                avg_max_feret = sum(all_max_feret_diams) / len(all_max_feret_diams) if len(all_max_feret_diams) > 0 else None
                avg_min_ax_len = sum(all_min_ax_lens) / len(all_min_ax_lens) if len(all_min_ax_lens) > 0 else None
                cell_count = len(np.unique(fps_mask)) - 1 
                cell_max = np.max(fps_mask)
                print(f"{img_name}:\nCell count: ({cell_count}) or cell_max: ({cell_max})")
                metric_dict = {
                  "file": img_name,
                  "method": "connected_comp_fps",
                  "cellprob_threshold": cell_prob,
                  "cell_count": cell_count,
                  "sd_max_feret": sd_max_feret,
                  "sd_min_ax_len": sd_min_ax_len,
                  "avg_max_feret": avg_max_feret,
                  "avg_min_ax_len": avg_min_ax_len,
                }
                all_metrics.append(metric_dict)
  
            else:    
                ## "cellpose": recop_masks, # ADD WHEN FLOWS ARE ADDED TO TRAINING LOOP
                inst_masks =  {
                "connected_comp": cc_label_mask_seq,
                "watershed_min_4": watershed_min,
                "fps": fps_mask,
                }
                
                for name, array in inst_masks.items(): 
                    for thresh in thresholds:
                        ap, tp, fp, fn = map(float, metrics.average_precision(mask_np, array, threshold=thresh))
                        metric_dict = {
                            "file": img_name,
                            "threshold": thresh,
                            "cellprob_threshold": cell_prob,
                            "epoch": epoch,
                            "inst_seg_type": name,
                            "train_test": train_test,
                            "ap": ap,
                            "tp": tp,
                            "fp": fp,
                            "fn": fn
                            }
                        all_metrics.append(metric_dict)
                        
    metrics_df = pd.DataFrame(all_metrics) ## df with all results per batch 
    
    if mask is not None and cht_binary is not None:
        if len(cellprob_thresholds) > 1:
            mean_by_method_thresh = metrics_df.groupby(["inst_seg_type", "threshold", "cellprob_threshold"])[["ap", "tp", "fp", "fn"]].mean()
        else:
            mean_by_method_thresh = metrics_df.groupby(["inst_seg_type", "threshold"])[["ap", "tp", "fp", "fn"]].mean()
        print("\n=== Average Metrics by Method and Threshold ===")
        print(mean_by_method_thresh) ## check if human-readable
        
    return metrics_df, med_cell_area, ninety_five_perc_area


def compute_detected_cell_percentage(mask, image_path, padding, fract_cell_threshold = 0.7):
    """
    Computes the % of cells in "_seg.npy" file that meet IoU threshold
    Note: "seg_npy needs to be in same folder as those that created DatSet
    Args:
        mask: (as loaded by dataloader)
        image_path: (str) path of images -- passed thorugh dataloader
        padding(touple of 4 floats): tuple (left, top, right, bottom) for change in image height
        fract_cell_threshold (float): Fraction of cell in mask threshold for counting cell as detected in CHT
    Returns:
    detect_percentage (float): the % of detected cells at threshold for mask
    """
    def cell_overlap(cell_mask, mask_pred):
        height, width = cell_mask.shape
        if cell_mask.shape != mask_pred.shape: 
          print("Mismatch between cell and prediction shape")
          return 0
        bool_cell_mask = (cell_mask > 0)
        bool_mask_pred = (mask_pred > 0)
        intersection = np.sum(np.logical_and(bool_mask_pred, bool_cell_mask)) ## intersection of binary 1s overlap
        pred_size = np.sum(bool_cell_mask) # number of 1s in cell mask
        return intersection / pred_size if pred_size > 0 else 0 


    pred_mask = mask.cpu().detach().squeeze().numpy()
    pred_mask = (pred_mask > 0).astype(np.uint8)
    target_h, target_w = pred_mask.shape

    seg_npy_path = str(image_path).replace(".png", "_seg.npy")

    if not os.path.exists(seg_npy_path):
        print(f"No seg_npy file for {image_path}")
        return None
    seg_mask = np.load(seg_npy_path, allow_pickle=True).item()
    seg_mask_flat = seg_mask['masks']
    left, top, right, bottom = padding
    seg_mask_resize = np.pad(seg_mask_flat, 
                            ((top, bottom),#(top, bottom)
                            (left, right)), #(left,right)
                            mode='constant',
                            constant_values = 0)
    if seg_mask_resize.shape != pred_mask.shape:
        seg_mask_resize_img = Image.fromarray(seg_mask_resize.astype(np.uint8))
        shrink_mask = transforms.Resize((target_h, target_w), interpolation=InterpolationMode.NEAREST)
        seg_mask_resize_img_shrunk = shrink_mask(seg_mask_resize_img)
        seg_mask_resize_np = np.array(seg_mask_resize_img_shrunk)
        seg_mask_resize = np.rint(seg_mask_resize_np).astype(np.uint8)

    max_cell = max(1, seg_mask_resize.max())

    detected_cells = 0
    for i in range(1, max_cell + 1):
        cell_mask = np.array(seg_mask_resize == i).astype(np.uint8)## binary mask
        fract_cell = cell_overlap(cell_mask, pred_mask)
        if fract_cell >= fract_cell_threshold:
            detected_cells += 1

    fractional_cells = detected_cells/max_cell
    return fractional_cells 
  

def gen_original_dimension_mask(pred_mask, 
                                og_dimensions, 
                                padding,
                                cellprob_threshold = 0.5):
    '''
    pred_mask(np_array) : predicted mask for interpolated, resized (shrunk) images
    og_dimensions(tuple of 2 integers): should by WidthXHeight of original image
    padding(tuple: 4 of two integers): padding that created original larger, square image that was subsequently interpolated
    '''
    ## previous padding that created large square image before OG interpolation
    prev_left_pad, prev_top_pad, prev_right_pad, prev_bottom_pad = padding

    large_square_height = int(prev_top_pad + prev_bottom_pad +og_dimensions[1])
    large_square_width = int(prev_left_pad + prev_right_pad + og_dimensions[0])
    
    if large_square_width != large_square_height:
      raise ValueError(f"Height ({large_square_height}) and Width ({large_square_width}) are not equal")

    ## calculate cutoff points
    right_slice_dim = large_square_height-prev_right_pad
    top_slice_dim = large_square_height-prev_top_pad
    
    if isinstance(pred_mask, torch.Tensor):
        y_probs = check_sigmoid(pred_mask)
        y_probs = y_probs.detach().cpu().numpy()  ## cleaning up y_pred to be binary label
        y_probs = y_probs.squeeze()
    elif isinstance(pred_mask, np.ndarray):
        y_probs = check_sigmoid(pred_mask)
        y_probs = y_probs.squeeze()
    else:
        raise TypeError("y_probs map type is {type(ypd)} not np.ndarray or .Tensor")
      
    yb = (y_probs >= cellprob_threshold).astype(np.uint8)
    pil = Image.fromarray((yb * 255).astype(np.uint8))

    resize_square_mask = transforms.Resize((large_square_height, large_square_height), interpolation=InterpolationMode.NEAREST)
    large_square_pred_mask = resize_square_mask(pil)
    
    # back to numpy, and restore 0/1 or 0/1/2/3/4/...N for cells
    large_square_pred_mask_np = np.array(large_square_pred_mask)
      
    y0, y1 = prev_top_pad, prev_top_pad + og_dimensions[1]
    x0, x1 = prev_left_pad, prev_left_pad + og_dimensions[0]
    og_image = large_square_pred_mask_np[y0:y1, x0:x1]
    return(og_image)

def gen_original_dimension_mask_batchwise(
    y_pred, 
    paths, 
    padding, 
    hw_og_dim, 
    cellprob_threshold=0.5
):
    """
    y_pred (Tensor[B,...]): model outputs for B images
    paths (List[str] length B): original image filepaths
    padding_batch (Tensor[B,4]): per-sample (left,top,right,bottom)
    og_dim_batch   (Tensor[B,2]): per-sample (orig_w,orig_h)
    """
    # Iterate over each sample in the batch
    for pmask, im_path, pad_tensor, og_tensor in zip(y_pred, paths, padding, hw_og_dim):
        #Convert to plain Python tuples
        pad    = tuple(pad_tensor.tolist())   # (left, top, right, bottom)
        og_dim = tuple(og_tensor.tolist())    # (orig_w, orig_h)

        print(f"IN BATCHWISE PADDING {pad}")

        #  save the mask
        mk_path = im_path.replace(".png", "_mask.png")
        og_dim_mask = gen_original_dimension_mask(
            pred_mask         = pmask,
            og_dimensions     = og_dim,
            padding           = pad,
            cellprob_threshold= cellprob_threshold
        )
        Image.fromarray(og_dim_mask).save(mk_path)
                
## unique_model_path
#model_path = os.path.join(output_path,save_pth)
## unique output path for csv 
#csv_output_path = os.path.join(output_path,save_csv)
##---------------------TRAIN UNET FUNCTION START -------------------------------
def train_unet(root_dir,
               model_path,
               output_path,
               aug_type,
               rgb_to_grey='rgb', 
               train_aug_multiply = 5, 
               batch_size = 16,
               learning_rate = 3e-4,
               epochs = 20,
               fract_cell_threshold = 0.7,
               needs_interpol = True,
               mask_type = "tail",
               weighted_BCEWithLogitsLoss = False, 
               starting_model = None,
               number_non_improve = 10, 
               implementation = "Unet"):

    """
    Function to load in datasets created by Torchvision transformations,
    Run UNET model until a given number of Epochs and output metrics

    input:
    root_dir(str): file locations for images -- should have train + test folders inside
    model_path (str): directory for state directory of UNet models
    output_path (str): directory for metrics' csvs
    aug_type (str): type of augmentation approach in Class of create_dataset_transformations.py
    rgb_to_grey (str): fixed grayscale weighting (e.g., 0.299 R + 0.587 G + 0.114 B)
      "learn_grey" = 1x1 convolution network trained for greyscale conversion
      "stdgreyconv" = fixed grayscale weighting (e.g., 0.299 R + 0.587 G + 0.114 B)
      "rgb" = keep rgb 3 channels
        ---T!!!THINK THIS ONLY WORKS IF WE ARE WORKING WITH MULTIPLE CHANNELS
        ---!!!!NEED TO TEST THIS
    train_aug_multiply(int): # of augmentations per given training image
    batch_size = # of training samples in one pass to update weights
    learning_rate = step size of moving towards loss function -- default taken from Carvana ex.
    epochs (int): # of epochs or training iterations
    fract_cell_threshold (float): Fraction of cell in mask threshold for counting cell as detected in CHT
    mask_type(str) : either "tail" or "hspc" -- different ground truths depending on model
    weighted_BCEWithLogitsLoss(bol): True for calculated greater weight for positive class due to imbalence
    starting_model(str): path to a previous model to start at those given weights 

    output:
    saved_model(.pth): state dictionary of Pytorch model at diff checkpoints
    df_metrics(df, polar): polar df saved as csv that has loss, dcs for train test at each epoch
    *** also outputs two plots 1. dice over epcohs, 2. loss over epochs
    """
    
    ## loading in pandas for csv of hspcs counts
    hspcs_count_df = pl.read_csv('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_counted_images/combined_all_treatment_counts_cleaned_hspcs.csv')
    
    # getting date to save in output names 
    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
    
    ## counter for no improvement
    n_stagnent = 0
    
    # creating name, and filepaths for .pth(actual model), .csv(model metrics)
    root_base = os.path.basename(root_dir)
    if weighted_BCEWithLogitsLoss:
      weighted_tf = "weight"
    else:
      weighted_tf = "noweight"
    if implementation != "Unet":
        save_name = (f"{implementation}_{rgb_to_grey}_{aug_type}_{date_mm_dd_yyyy}_{root_base}_{weighted_tf}")
    else:
        save_name = (f"{rgb_to_grey}_{aug_type}_{date_mm_dd_yyyy}_{root_base}_{weighted_tf}")
    save_pth = (f"{save_name}_ckpt.pth")
    metric_csv = (f"{save_name}_met.csv")
    ap_metrics_csv = (f"{save_name}_ap_metrics.csv")
    hspcs_csv = (f"{save_name}_hspcs_dice.csv")
    
    print(f"aug_type = {aug_type}")
    
    if mask_type == "tail":
        mask_suffix = "_mask.png"
    elif mask_type == "hspc":
        mask_suffix = "_seg.npy"
    else:
        raise NameError(f'mask_type variable must either be "tail" or "hspc" but is {mask_type}')

    # init dataset for training
    train_dataset = TailDataset(
        root_path=root_dir,
        aug_type=aug_type,
        dataset_type="train",
        mask_type = mask_type,
        train_transform=True,  # Use training transformations
        train_aug_multiply=train_aug_multiply   # Multiply dataset size with augmentations
    )

    # init dataset for testing
    test_dataset = TailDataset(
        root_path=root_dir,
        aug_type=aug_type,
        dataset_type="test",
        mask_type = mask_type,
        train_transform=False  # No augmentations for test set
    )

    # Create DataLoaders for data loading -- using 8 workers 
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=8)

    # device should be cuda 
    device = "cuda" if torch.cuda.is_available() else "cpu"
  

    # using Adam optomizer 
    if implementation == "attention":
        model = Attention_Unet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "r2unet":
        model = R2U_Net(in_channels=3, out_channels=1, t=2, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "small_UNet":
        model = small_UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    else:    
        model = UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    
    ## loads in previous model if is not None 
    if starting_model is not None:
        model.load_state_dict(torch.load(starting_model))
        print(f"Loading model {starting_model}")
    
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)

    # calculating average weight for class imbalence
    all_weights = []
    train_dir = os.path.join(root_dir, "train")
    train_dir_terms = os.listdir(train_dir)
    threshold = 124 
    
    if mask_type == "tail":
      for filename in train_dir_terms:
          if filename.endswith(mask_suffix):
              mask_path = os.path.join(train_dir, filename)
              cht_region_path = mask_path.replace("_seg.npy", "_mask.png") # needed for hspc
              mask = Image.open(mask_path).convert("L")
              mask_array = np.array(mask)
              mask_np_binary = (mask_array > threshold).astype(np.uint8)
              pos_pixels = np.count_nonzero(mask_np_binary)
              neg_pixels = (np.size(mask_np_binary))-pos_pixels
              if pos_pixels == 0:
                  print(f"Warning: no positive pixels in {filename}")
                  continue
              all_weights.append(neg_pixels/(pos_pixels*2))
      if all_weights:
          sqrt_avg_weight_val = sqrt(sum(all_weights) / len(all_weights))
          print(f"The weight of the is Sqrt(Neg/Pos*2) or {sqrt_avg_weight_val}")
          chosen_weight = torch.tensor([sqrt_avg_weight_val], dtype=torch.float32, device=device)
      else:
          print("No valid masks found — using pos_weight = 1")
          chosen_weight = torch.tensor([1.0], dtype=torch.float32, device=device)



    # i do not know if i need optomizer 
    if weighted_BCEWithLogitsLoss and mask_type == "hspc":
          criterion = nn.BCEWithLogitsLoss(reduction='none')
    elif weighted_BCEWithLogitsLoss and mask_type == "tail":
          criterion = nn.BCEWithLogitsLoss(pos_weight = chosen_weight)
    else:
          criterion = nn.BCEWithLogitsLoss()

    # emptying cache 
    torch.cuda.empty_cache()

    train_losses = []
    train_dcs = []
    train_cell_percs = []
    test_losses = []
    test_dcs = []
    test_cell_percs = []
    hspcs_counts_df_list = []
    ap_dfs = []
    epochs_list = []

    for epoch in tqdm(range(epochs)):
        model.train()
        
        train_running_loss = 0
        train_running_dc = 0
        train_running_cell_perc = 0
        epochs_list.append(epoch+1)
  
        for idx, (img, mask, image_path, padding, hw_og_dim, cht_binary, wgt_map) in enumerate(tqdm(train_loader, position=0, leave=True)):
            img = img.float().to(device)
  
            if mask_type == "hspc":
                mask_int = mask
                mask = mask.to(torch.float32)
                mask = (mask > 0).float().to(device)            
            elif mask_type == "tail":
                mask = mask.float().to(device)
  
            y_pred = model(img)
            optimizer.zero_grad()
            
            dc = dice_coefficient(y_pred, mask)
            
            if mask_type == "hspc":
                med_cell_area = None
                ninety_five_perc_area = None ## will have to recalclate as train_test = train
                ap_metrics_df, med_cell_area, ninety_five_perc_area = compare_instance_seg(y_pred=y_pred, 
                                      img=img, 
                                      mask=mask_int, 
                                      image_path=image_path, 
                                      cht_binary=cht_binary, 
                                      thresholds = [0.25, 0.50, 0.75], 
                                      epoch=epoch,
                                      train_test = "train",
                                      cellprob_thresholds = [0.5], 
                                      med_cell_area=med_cell_area, 
                                      ninety_five_perc_area=ninety_five_perc_area,
                                      save_prob_maps = False,
                                      save_fps_dir = None)
                ap_dfs.append(ap_metrics_df)
            
            if mask_type == "hspc":
                if torch.any(cht_binary > 0):
                    cht_binary = cht_binary.float().to(device)
                    wgt_map = wgt_map.float().to(device)
                    per_pix_loss = criterion(y_pred, mask)
                    scale_loss = per_pix_loss * cht_binary * wgt_map
                    loss = scale_loss.sum() / cht_binary.sum()
                else:
                    # if no CHT region, fallback to full loss
                    loss = criterion(y_pred, mask)
                    wgt_map = wgt_map.float().to(device)
                    scale_loss = loss * wgt_map
                    loss = torch.mean(scale_loss)
            elif mask_type == "tail":
                loss = criterion(y_pred, mask)
            else:
                print(f"Mask_type {mask_type} current logic only supports hspcs or tail")
            
             # 'padding' is now a list of 4 Tensors or a Tensor of shape [4, batch_size].
            lefts = padding[0]
            tops = padding[1]
            rights = padding[2]
            bottoms = padding[3]
            train_all_cell_perc = []
  
            for i in range(img.shape[0]):  # i in [0..batch_size-1]
    
                # computing single image dice -- connecting to csv of counts
                single_dice = dice_coefficient(y_pred[i], mask[i])
                single_image_path = os.path.basename(image_path[i])
                # check if the current image exists in the DataFrame's "real_path" column
                df_check = hspcs_count_df.with_columns(
                    pl.col("real_path").is_in([single_image_path]).alias("contains")
                )
                
                if df_check.select(pl.col("contains").any()).item():
                  hspcs_row = hspcs_count_df.filter(pl.col("real_path") == single_image_path)
                  hspcs_comb = hspcs_row.with_columns([
                        pl.lit(single_dice).alias("single_dice"),
                        pl.lit(epoch).alias("epoch"),
                        pl.lit(idx).alias("batch_idx"),
                        pl.lit(i).alias("term_idx"),
                        pl.lit("train").alias("train_test_type")
                  ])
                  hspcs_counts_df_list.append(hspcs_comb)
                # else:
                #     # if print_hspcs == False:
                #     #     print("No HSPCs annotation")
                #     #     print_hspcs = True
                    
                single_left = int(lefts[i].item())
                single_top = int(tops[i].item())
                single_right = int(rights[i].item())
                single_bottom = int(bottoms[i].item())
        
                #  have one sample's in the form of integers:
                single_padding = (single_left, single_top, single_right, single_bottom)
                
                # print(f"image_path::: {image_path[i]}")
                # print(f"single_padding::: {single_padding}")
                
                if needs_interpol:
                  # pass  to 'compute_detected_cell_percentage'
                    cell_perc = compute_detected_cell_percentage(mask=y_pred[i],
                                                                 image_path=image_path[i],
                                                                 padding=single_padding,
                                                                 fract_cell_threshold=0.7)
                    if cell_perc is None:
                        continue ## skip is None
                    train_all_cell_perc.append(cell_perc)
              
            if needs_interpol:
                train_avg_cell_perc = sum(train_all_cell_perc) / len(train_all_cell_perc) if train_all_cell_perc else 0                      
                train_running_cell_perc += train_avg_cell_perc
                train_cell_perc = train_running_cell_perc / (idx + 1)
                
            train_running_loss += loss.item()
            train_running_dc += dc.item()
            
            
            loss.backward()
            optimizer.step()
  
        train_loss = train_running_loss / (idx + 1)
        train_dc = train_running_dc / (idx + 1)
        
        if needs_interpol:
            train_cell_percs.append(train_cell_perc)
    
        train_losses.append(train_loss)
        train_dcs.append(train_dc)
  
        model.eval()
        test_running_loss = 0
        test_running_dc = 0
        test_running_cell_perc = 0
        with torch.no_grad():
            for idx, (img, mask, image_path, padding, hw_og_dim, cht_binary, wgt_map) in enumerate(tqdm(test_loader, position=0, leave=True)):
                img = img.float().to(device)
                
                if mask_type == "hspc":
                    mask_int = mask
                    mask = mask.to(torch.float32)
                    mask = (mask > 0).float().to(device)            
                elif mask_type == "tail":
                    mask = mask.float().to(device)
                else:
                    print(f"Mask type: {mask_type} must be hspc or tail")
                    
                y_pred = model(img)
                
                if mask_type == "hspc":
                    if torch.any(cht_binary > 0):
                        cht_binary = cht_binary.float().to(device)
                        wgt_map = wgt_map.float().to(device)
                        per_pix_loss = criterion(y_pred, mask)
                        scale_loss = per_pix_loss * cht_binary * wgt_map
                        loss = scale_loss.sum() / cht_binary.sum()
                    else:
                        # if no CHT region, fallback to full loss
                        loss = criterion(y_pred, mask)
                        wgt_map = wgt_map.float().to(device)
                        scale_loss = loss * wgt_map
                        loss = torch.mean(scale_loss)
                elif mask_type == "tail":
                    loss = criterion(y_pred, mask)
                else:
                    print(f"Mask_type {mask_type} current logic only supports hspcs or tail")
            
                dc = dice_coefficient(y_pred, mask)
                if mask_type == "hspc":
                    ap_metrics_df, med_cell_area, ninety_five_perc_area = compare_instance_seg(y_pred=y_pred, 
                                          img=img, 
                                          mask=mask_int, 
                                          image_path=image_path, 
                                          cht_binary=cht_binary, 
                                          thresholds = [0.25, 0.50, 0.75], 
                                          epoch=epoch,
                                          train_test = "test", 
                                          cellprob_thresholds = [0.5],
                                          med_cell_area=med_cell_area, 
                                          ninety_five_perc_area=ninety_five_perc_area, 
                                          save_prob_maps = False,
                                          save_fps_dir = None)
                                
                    ap_dfs.append(ap_metrics_df)
  
                # 'padding' is now a list of 4 Tensors or a Tensor of shape [4, batch_size].
                lefts = padding[0]
                tops = padding[1]
                rights = padding[2]
                bottoms = padding[3]
                
                test_all_cell_perc = []
                for i in range(img.shape[0]):  # i in [0..batch_size-1]
                  
                    # computing single image dice -- connecting to csv of counts
                    single_dice = dice_coefficient(y_pred[i], mask[i])
                    single_image_path = os.path.basename(image_path[i])
                    # check if the current image exists in the DataFrame's "real_path" column
                    df_check = hspcs_count_df.with_columns(
                        pl.col("real_path").is_in([single_image_path]).alias("contains")
                    )
                    
                    if df_check.select(pl.col("contains").any()).item():
                      hspcs_row = hspcs_count_df.filter(pl.col("real_path") == single_image_path)
                      hspcs_comb = hspcs_row.with_columns([
                            pl.lit(single_dice).alias("single_dice"),
                            pl.lit(epoch).alias("epoch"),
                            pl.lit(idx).alias("batch_idx"),
                            pl.lit(i).alias("term_idx"),
                            pl.lit("test").alias("train_test_type")
                      ])
                      hspcs_counts_df_list.append(hspcs_comb)
                    # else:
  
                    single_left = int(lefts[i].item())
                    single_top = int(tops[i].item())
                    single_right = int(rights[i].item())
                    single_bottom = int(bottoms[i].item())
            
                    #  have one sample's in the form of integers:
                    single_padding = (single_left, single_top, single_right, single_bottom)
                    
  
                    if needs_interpol:
                      # pass  to 'compute_detected_cell_percentage'
                        cell_perc = compute_detected_cell_percentage(mask=y_pred[i],
                                                                     image_path=image_path[i],
                                                                     padding=single_padding,
                                                                     fract_cell_threshold=0.7)
                        if cell_perc is None:
                            continue ## skip
                        test_all_cell_perc.append(cell_perc)  
                
                if needs_interpol:
                    test_avg_cell_perc = sum(test_all_cell_perc) / len(test_all_cell_perc) if test_all_cell_perc else 0                      
                    test_running_cell_perc += test_avg_cell_perc
                        
                test_running_loss += loss.item()
                test_running_dc += dc.item()
                
            test_loss = test_running_loss / (idx + 1)
            test_dc = test_running_dc / (idx + 1)
            
            if needs_interpol:
                test_cell_perc = test_running_cell_perc / (idx + 1)
  
        test_losses.append(test_loss)
        test_dcs.append(test_dc)
        if needs_interpol:
            test_cell_percs.append(test_cell_perc)
        
        print("-" * 30)
        print(f"Training Loss EPOCH {epoch + 1}: {train_loss:.4f}")
        print(f"Training DICE EPOCH {epoch + 1}: {train_dc:.4f}")
        if aug_type == "original" and needs_interpol == True:
          print(f"Training Cell %epochs Cover {epoch + 1}: {train_cell_perc:.4f}")
        print("\n")
        print(f"Validation Loss EPOCH {epoch + 1}: {test_loss:.4f}")
        print(f"Validation DICE EPOCH {epoch + 1}: {test_dc:.4f}")
        if needs_interpol:
          print(f"Validation Cell % Cover {epoch + 1}: {test_cell_perc:.4f}")
          print("-" * 30)
          
        ## NEEDS TO BE LAST -- IF NOT WILL BREAK PREMATRUALY 
        ## counts the number of times -- has not improved
        if epoch == 0:
            min_test_loss = min(test_losses) # making sure doesnt take current one
        else:
            min_test_loss = min(test_losses[:-1]) # making sure doesnt take current one
  
        if test_loss < min_test_loss:
            n_stagnent = 0
        else:
            n_stagnent += 1
        if n_stagnent >= number_non_improve:
            print(f"Epoch {epoch + 1} complete. Best loss: {min_test_loss:.4f}")
            break ## stop the training


    # creating polar structure 
    df_loss_dc_export = pl.DataFrame({
        "epochs_list": epochs_list,
        "train_loss": train_losses,
        "test_loss": test_losses,
        "train_dc": train_dcs,
        "test_dc": test_dcs
    })
  
  
    if train_cell_percs:  # only add these columns if they exist
      df_loss_dc_export = df_loss_dc_export.with_columns(
          pl.Series("train_cell_perc", train_cell_percs)
      )
    
    if test_cell_percs:  # only add these columns if they exist
      df_loss_dc_export = df_loss_dc_export.with_columns(
          pl.Series("test_cell_perc", test_cell_perc)
      )
  
    ## unique_model_path
    model_path = os.path.join(output_path,save_pth)
    
    ## Saving the model
    torch.save(model.state_dict(), model_path)
    
    ## unique output path for csv 
    metric_output_path = os.path.join(output_path,metric_csv)
    hspcs_count_output_path = os.path.join(output_path,hspcs_csv)
    ap_metrics_output_path = os.path.join(output_path,ap_metrics_csv)
  
    # save the polars df as a csv
    df_loss_dc_export.write_csv(metric_output_path)
    print(f"Sucessful Loss/DICE csv {os.path.exists(metric_output_path)}")

    
    ## concentrate and then save hspcs count as csv
    # first, determine a standard schema based on the first DataFrame
    if hspcs_counts_df_list:
        schema = hspcs_counts_df_list[0].schema
        
        # all df to same schema
        hspcs_counts_df_list = [
            i.cast(schema) for i in hspcs_counts_df_list
        ]
    
        # Now concatenate
        hspcs_counts_df = pl.concat(hspcs_counts_df_list, how="vertical")
        hspcs_counts_df.write_csv(hspcs_count_output_path)
    else:
        print("hspcs_counts_df_list is empty. No export of hspcs counts.")
    
    ## save ap_dfs panda to csv
    if mask_type == 'hspc': 
        metric_ap_df = pd.concat(ap_dfs)
        metric_ap_df.to_csv(ap_metrics_output_path, index=False)
        print(f"Sucessful Metric AP csv {os.path.exists(ap_metrics_output_path)}")
    
    ## only want path to save if there is a saved model !!!
    if os.path.exists(model_path) and os.path.exists(ap_metrics_output_path):    
        return(model_path)    
  
    # plt.figure(figsize=(12, 5))
    # plt.subplot(1, 2, 1)
    # plt.plot(epochs_list, train_losses, label='Training Loss')
    # plt.plot(epochs_list, test_losses, label='Validation Loss')
    # plt.xticks(ticks=list(range(1, epochs + 1, 1))) 
    # plt.title('Loss over epochs')
    # plt.xlabel('Epochs')
    # plt.ylabel('Loss')
    # plt.grid()
    # plt.tight_layout()
    # 
    # plt.legend()
    # 
    # plt.subplot(1, 2, 2)
    # plt.plot(epochs_list, train_dcs, label='Training DICE')
    # plt.plot(epochs_list, test_dcs, label='Validation DICE')
    # plt.xticks(ticks=list(range(1, epochs + 1, 1)))  
    # plt.title('DICE Coefficient over epochs')
    # plt.xlabel('Epochs')
    # plt.ylabel('DICE')
    # plt.grid()
    # plt.legend()
    # 
    # plt.tight_layout()
    # plt.show()
    # 
    # if aug_type == "original":
    #     plt.subplot(1, 2, 2)
    #     plt.plot(epochs_list, train_cell_percs, label = "Training % Cover")
    #     plt.plot(epochs_list, test_cell_percs, label = "Validation % Cover")
    #     plt.xticks(ticks=list(range(1, epochs + 1, 1)))  
    #     plt.title('% HSPCS Cells in Predicted CHT')
    #     plt.xlabel('Epochs')
    #     plt.ylabel('DICE')
    #     plt.grid()
    #     plt.legend()
    # 
    #     plt.tight_layout()
    #     plt.show()
## TRAIN UNET FUNCTION END --------------------------------------------

##---------------------=TEST UNET FUNCTION START -------------------------------
def test_unet(model_path,
              root_dir,  
              output_path,
              aug_type,
              rgb_to_grey='rgb', 
              batch_size = 16,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "tail",
              weighted_BCEWithLogitsLoss = False, 
              implementation = "Unet", 
              save_prob_maps = False, 
              cellprob_thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
              validation = False):
    """
    Function to load in datasets created by Torchvision transformations,
    And test already trained UNET model and print out metrics

    input:
    model_dir (str): directory for state directory of UNet models
    model_name (str): name of model in directory 
    root_dir (str): file locations for images -- should have train + test folders inside
    output_path (str): path for csv of metrics on test images
    batch_size (int): number of images/masks per batch
    fract_cell_threshold (float): Percentage of cell in mask threshold for counting cell as detected in CHT
    mask_type(str) : either "tail" or "hspc" -- different ground truths depending on model
    weighted_BCEWithLogitsLoss(bol): True for calculated greater weight for positive class due to imbalence
    save_prob_maps (bol): save the probability maps -- esp when computing for full image
    output:
    given_metrics(df, polar): polar df saved as csv that has loss, dcs for test with given params etc
    """
    ## loading in pandas for csv of hspcs counts
    hspcs_count_df = pl.read_csv('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_counted_images/combined_all_treatment_counts_cleaned_hspcs.csv')

    ## i.e. save_name = (f"rgb_{aug_type}_{date_mm_dd_yyyy}")
    if not os.path.exists(model_path):
        model_path = os.path.expanduser(model_path)
    if not os.path.exists(root_dir):
        root_dir = os.path.expanduser(root_dir)
    if not os.path.exists(output_path):
        if output_path.startswith("~/"):
            output_path = os.path.expanduser(output_path)
        if not os.path.exists(output_path):
            output_path = os.makedirs(output_path)
    
    ## getting the model name
    model_name = os.path.basename(model_path)    
  
    model_name_list = model_name.split('_')
    
    if model_name_list[0].startswith("attention") or model_name_list[0].startswith("r2unet") or model_name_list[0].startswith("small_UNet"):
        if "weight" in model_name_list or "noweight" in model_name_list or "noweights" in model_name_list or  "withweights" in model_name_list:
            implementation, rgb_to_grey, aug_type, month_train, day_train, year_train, weighted_tf, *rest = model_name_list
            if weighted_tf.startswith("with") or weighted_tf.startswith("weight"):
                weighted_BCEWithLogitsLoss = True
            else: 
                weighted_BCEWithLogitsLoss = False
        else:    
            implementation, rgb_to_grey, aug_type, weight_string, month_train, day_train, year_train, *rest = model_name_list
    else:        
        if "weight" in model_name_list or "noweight" in model_name_list or "noweights" in model_name_list or  "withweights" in model_name_list:
            rgb_to_grey, aug_type, month_train, day_train, year_train, weighted_tf, *rest = model_name_list
            if weighted_tf.startswith("with") or weighted_tf.startswith("weight"):
                weighted_BCEWithLogitsLoss = True
            else: 
                weighted_BCEWithLogitsLoss = False
        else:    
            print(model_name_list)
            rgb_to_grey, aug_type, month_train, day_train, year_train, *rest = model_name_list

    root_dir_with_pth = '_'.join(rest)
    root_dir_clean = root_dir_with_pth.rsplit('.', 1)[0]
    
    ## saving date of testing
    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
    
    ## root name 
    root_samples_name = os.path.basename(root_dir)
    
    ## ammended root for the new masks 
    new_masks_root = os.path.join(root_dir+'_original_size_pred_masks')
    if not os.path.exists(new_masks_root):
        os.makedirs(new_masks_root)
    
    if mask_type == "tail":
        mask_suffix = "_mask.png"
    elif mask_type == "hspc":
        mask_suffix = "_seg.npy"
    else:
        raise NameError(f'mask_type variable must either be "tail" or "hspc" but is {mask_type}')

    
    # expanding output path
    csv_save_name = (f"{root_samples_name}_{rgb_to_grey}_{aug_type}_tested_{date_mm_dd_yyyy}.csv")
    metric_save_name = (f"{root_samples_name}_{rgb_to_grey}_{aug_type}_tested_{date_mm_dd_yyyy}_ap_metrics.csv")
    spec_output_csv = os.path.join(output_path,csv_save_name)
    metric_output_csv = os.path.join(output_path,metric_save_name)
    
    if validation:
        dataset_type = "validation"
    else:    
        dataset_type = "test"
    
    # Create the test dataset / loader
    test_dataset = TailDataset(
        root_path=root_dir,
        aug_type=aug_type,
        dataset_type=dataset_type,  
        mask_type = mask_type, # specifically for test data
        train_transform=False  # no augmentations for test
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False)
        
    model_dir = os.path.dirname(model_path)
    if not os.path.exists(model_dir):
        model_dir = os.path.expanduser(model_dir)

    # device should be cuda 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ## setting up what model is first
    model = UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)

    ## loading in state dict -- this rn will be epoch 20
    model.load_state_dict(torch.load(model_path))
    
    ap_dfs = []
    all_weights = []
    root_dir_terms = os.listdir(root_dir)
    threshold = 128 # You can adjust this threshold as needed
    
    if mask_type == "tail":
      for filename in train_dir_terms:
          if filename.endswith(mask_suffix):
              mask_path = os.path.join(train_dir, filename)
              cht_region_path = mask_path.replace("_seg.npy", "_mask.png") # needed for hspc
              mask = Image.open(mask_path).convert("L")
              mask_array = np.array(mask)
              mask_np_binary = (mask_array > threshold).astype(np.uint8)
              pos_pixels = np.count_nonzero(mask_np_binary)
              neg_pixels = (np.size(mask_np_binary))-pos_pixels
              if pos_pixels == 0:
                  print(f"Warning: no positive pixels in {filename}")
                  continue
              all_weights.append(neg_pixels/(pos_pixels*2))
      if all_weights:
          sqrt_avg_weight_val = sqrt(sum(all_weights) / len(all_weights))
          print(f"The weight of the is Sqrt(Neg/Pos*2) or {sqrt_avg_weight_val}")
          chosen_weight = torch.tensor([sqrt_avg_weight_val], dtype=torch.float32, device=device)
      else:
          print("No valid masks found — using pos_weight = 1")
          chosen_weight = torch.tensor([1.0], dtype=torch.float32, device=device)

          
    if all_weights:
        avg_weight_val = sum(all_weights) / len(all_weights)
        print(f"The weight is (Neg/Pos*2) or {sqrt_avg_weight_val}")
        chosen_weight = torch.tensor([sqrt_avg_weight_val], dtype=torch.float32, device=device)
    else:
        print("No valid masks found — using pos_weight = 1")
        chosen_weight = torch.tensor([1.0], dtype=torch.float32, device=device)
    
    # i do not know if i need optomizer 
    if weighted_BCEWithLogitsLoss and mask_type == "hspc":
          criterion = nn.BCEWithLogitsLoss(reduction='none')
    elif weighted_BCEWithLogitsLoss and mask_type == "tail":
          criterion = nn.BCEWithLogitsLoss(pos_weight = chosen_weight)
    else:
          criterion = nn.BCEWithLogitsLoss()

    model.eval()
    
    test_running_loss = 0
    test_running_dc = 0
    test_running_cell_perc = 0
    with torch.no_grad():
        for idx, (img, mask, image_path, padding, hw_og_dim, cht_binary, wgt_map) in enumerate(tqdm(test_loader, position=0, leave=True)):
            img = img.float().to(device)
            
            if mask_type == "hspc":
                mask_int = mask
                mask = mask.to(torch.float32)
                mask = (mask > 0).float().to(device)            
            elif mask_type == "tail":
                mask = mask.float().to(device)
            else:
                print(f"Mask type: {mask_type} must be hspc or tail")
                
            y_pred = model(img)
            
            if mask_type == "hspc":
                if torch.any(cht_binary > 0):
                    cht_binary = cht_binary.float().to(device)
                    wgt_map = wgt_map.float().to(device)
                    per_pix_loss = criterion(y_pred, mask)
                    scale_loss = per_pix_loss * cht_binary * wgt_map
                    loss = scale_loss.sum() / cht_binary.sum()
                else:
                    # if no CHT region, fallback to full loss
                    loss = criterion(y_pred, mask)
                    wgt_map = wgt_map.float().to(device)
                    scale_loss = loss * wgt_map
                    loss = torch.mean(scale_loss)
            elif mask_type == "tail":
                loss = criterion(y_pred, mask)
            else:
                print(f"Mask_type {mask_type} current logic only supports hspcs or tail")
        
            dc = dice_coefficient(y_pred, mask)
            if mask_type == "hspc":
                ap_metrics_df, med_cell_area, ninety_five_perc_area = compare_instance_seg(y_pred=y_pred, 
                                      img=img, 
                                      mask=mask_int, 
                                      image_path=image_path, 
                                      cht_binary=cht_binary, 
                                      thresholds = [0.25, 0.50, 0.75], 
                                      epoch=0,
                                      train_test = "test", 
                                      cellprob_thresholds = cellprob_thresholds,
                                      med_cell_area=8.9980950365118, 
                                      ninety_five_perc_area=14.0, 
                                      save_prob_maps = True,
                                      save_fps_dir = None)

                ap_dfs.append(ap_metrics_df)
    
            # 'padding' is now a list of 4 Tensors or a Tensor of shape [4, batch_size].
            lefts = padding[0]
            tops = padding[1]
            rights = padding[2]
            bottoms = padding[3]
            
            test_all_cell_perc = []
            for i in range(img.shape[0]):  # i in [0..batch_size-1]
              
                # computing single image dice -- connecting to csv of counts
                single_dice = dice_coefficient(y_pred[i], mask[i])
                single_image_path = os.path.basename(image_path[i])
                # check if the current image exists in the DataFrame's "real_path" column
                df_check = hspcs_count_df.with_columns(
                    pl.col("real_path").is_in([single_image_path]).alias("contains")
                )
                
                if df_check.select(pl.col("contains").any()).item():
                  hspcs_row = hspcs_count_df.filter(pl.col("real_path") == single_image_path)
                  hspcs_comb = hspcs_row.with_columns([
                        pl.lit(single_dice).alias("single_dice"),
                        pl.lit(idx).alias("batch_idx"),
                        pl.lit(i).alias("term_idx"),
                        pl.lit("test").alias("train_test_type")
                  ])
                  hspcs_counts_df_list.append(hspcs_comb)
                # else:
    
                single_left = int(lefts[i].item())
                single_top = int(tops[i].item())
                single_right = int(rights[i].item())
                single_bottom = int(bottoms[i].item())
        
                #  have one sample's in the form of integers:
                single_padding = (single_left, single_top, single_right, single_bottom)
                
    
                if needs_interpol:
                  # pass  to 'compute_detected_cell_percentage'
                    cell_perc = compute_detected_cell_percentage(mask=y_pred[i],
                                                                 image_path=image_path[i],
                                                                 padding=single_padding,
                                                                 fract_cell_threshold=0.7)
                    if cell_perc is None:
                        continue ## skip
                    test_all_cell_perc.append(cell_perc)  
            
            if needs_interpol:
                test_avg_cell_perc = sum(test_all_cell_perc) / len(test_all_cell_perc) if test_all_cell_perc else 0                      
                test_running_cell_perc += test_avg_cell_perc
                    
            test_running_loss += loss.item()
            test_running_dc += dc.item()
            
        test_loss = test_running_loss / (idx + 1)
        test_dc = test_running_dc / (idx + 1)
        
        if needs_interpol:
            test_cell_perc = test_running_cell_perc / (idx + 1)


    print("-" * 30)
    print(f"test loss: {test_loss:.4f}")
    print(f"test DICE: {test_dc:.4f}")
    # print(f"test % Cover: {test_cell_perc:.4f}")
    print("-" * 30)
    
        # creating polar structure 
    test_export_df = pl.DataFrame({
        "img_source": model_dir,
        "aug_type": aug_type,
        "color_transform": rgb_to_grey,
        "month_train": month_train, 
        "day_train": day_train, 
        "year_train": year_train,
        "test_loss": test_loss,
        "test_dc": test_dc,
    })
    # save the polars df as a csv
    test_export_df.write_csv(spec_output_csv)
    
    ## save ap_dfs panda to csv
    if mask_type == "hspc": 
        metric_ap_df = pd.concat(ap_dfs)
        metric_ap_df.to_csv(metric_output_csv, index=False)

##---------------------=TEST UNET FUNCTION START -------------------------------
def run_unet(model_path,
              root_dir,  
              output_path,
              aug_type,
              rgb_to_grey='rgb', 
              batch_size = 16,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "hspcs",
              implementation = "Unet", 
              save_prob_maps = True):
    """
    Function to load in datasets created by Torchvision transformations,
    And test already trained UNET model and print out metrics

    input:
    model_dir (str): directory for state directory of UNet models
    model_name (str): name of model in directory 
    root_dir (str): file locations for images -- should have train + test folders inside
    output_path (str): path for csv of metrics on test images
    batch_size (int): number of images/masks per batch
    fract_cell_threshold (float): Percentage of cell in mask threshold for counting cell as detected in CHT
    mask_type(str) : either "tail" or "hspc" -- here this refers to the "goals" of running UNET
      -- the "hspcs" refers to running a HSPC model on CHT patches to create probs.npy maps
      -- the "tail" refers to running a CHT "tail" model on full images to create CHT images (_mask.png)
    weighted_BCEWithLogitsLoss(bol): True for calculated greater weight for positive class due to imbalence
    save_prob_maps (bol): save the probability maps -- esp when computing for full image
    output:
    given_metrics(df, polar): polar df saved as csv that has loss, dcs for test with given params etc
    """
    ## loading in pandas for csv of hspcs counts
    hspcs_count_df = pl.read_csv('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_counted_images/combined_all_treatment_counts_cleaned_hspcs.csv')

    ## i.e. save_name = (f"rgb_{aug_type}_{date_mm_dd_yyyy}")
    if not os.path.exists(model_path):
        model_path = os.path.expanduser(model_path)
    if not os.path.exists(root_dir):
        root_dir = os.path.expanduser(root_dir)
    if not os.path.exists(output_path):
        if output_path.startswith("~/"):
            output_path = os.path.expanduser(output_path)
        if not os.path.exists(output_path):
            output_path = os.makedirs(output_path)
    
    ## getting the model name
    model_name = os.path.basename(model_path)    
    model_name_list = model_name.split('_')
    
    if model_name_list[0].startswith("attention") or model_name_list[0].startswith("r2unet") or model_name_list[0].startswith("small_UNet"):
        if "weight" in model_name_list or "noweight" in model_name_list or "noweights" in model_name_list or  "withweights" in model_name_list:
            implementation, rgb_to_grey, aug_type, month_train, day_train, year_train, *rest, weighted_tf, ext = model_name_list
            if weighted_tf.startswith("with") or weighted_tf.startswith("weight"):
                weighted_BCEWithLogitsLoss = True
            else: 
                weighted_BCEWithLogitsLoss = False
        else:    
            implementation, rgb_to_grey, aug_type, month_train, day_train, year_train, *rest, ext = model_name_list
    else:      
        implementation = "Unet"
        if "weight" in model_name_list or "noweight" in model_name_list or "noweights" in model_name_list or  "withweights" in model_name_list:
            rgb_to_grey, aug_type, month_train, day_train, year_train,  *rest, weighted_tf, ext= model_name_list
            if weighted_tf.startswith("with") or weighted_tf.startswith("weight"):
                weighted_BCEWithLogitsLoss = True
            else: 
                weighted_BCEWithLogitsLoss = False
        else:    
            print(model_name_list)
            rgb_to_grey, aug_type, month_train, day_train, year_train, *rest, ext = model_name_list

    training_dir_clean = '_'.join(rest)
    training_dir_clean = training_dir_clean.rsplit('.', 1)[0]
    
    ## saving date of testing
    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
    
    ## root name 
    root_samples_name = os.path.basename(root_dir)

    # expanding output path
    csv_save_name = (f"{root_samples_name}_{rgb_to_grey}_{aug_type}_tested_{date_mm_dd_yyyy}.csv")
    metric_save_name = (f"{root_samples_name}_{rgb_to_grey}_tested_{date_mm_dd_yyyy}_ap_metrics.csv")
    spec_output_csv = os.path.join(output_path,csv_save_name)
    metric_output_csv = os.path.join(root_dir,metric_save_name)
    
      ## create the test dataset / loader
    if mask_type == "hspc":
        inf_dataset = PatchInferenceDataset(image_dir=root_dir)
    elif mask_type == "tail":
        inf_dataset = TailInferenceDataset(image_dir=root_dir, aug_type = aug_type)
        
    inf_loader = DataLoader(inf_dataset,
                            batch_size=batch_size,
                            shuffle=True)

    # device should be cuda 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # using Adam optomizer 
    if implementation == "attention":
        model = Attention_Unet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "r2unet":
        model = R2U_Net(in_channels=3, out_channels=1, t=2, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "small_UNet":
        model = small_UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    else:    
        model = UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)

    ## loading in state dict -- this rn will be epoch 20
    model.load_state_dict(torch.load(model_path))
    
    if mask_type == "hspc":
        ap_dfs = []
        for idx, (img, path) in enumerate(tqdm(inf_loader, position=0, leave=True)):
            img = img.float().to(device)
            y_pred = model(img)
            ap_metrics_df, med_cell_area, ninety_five_perc_area = compare_instance_seg(y_pred=y_pred, 
                                  img=img, 
                                  mask=None, 
                                  image_path=path, 
                                  cht_binary=None, 
                                  thresholds = [0.25, 0.50, 0.75], 
                                  epoch=0,
                                  train_test = "test", 
                                  cellprob_thresholds = [0.5],
                                  med_cell_area=8.9980950365118, 
                                  ninety_five_perc_area=14.0, 
                                  save_prob_maps = save_prob_maps,
                                  save_fps_dir = None)
            ap_dfs.append(ap_metrics_df)   
            print("Returned df:\n", ap_metrics_df)
            print("Shape:", ap_metrics_df.shape)
        metrics_df = pd.concat(ap_dfs)    
        metrics_df.to_csv(metric_output_csv, index=False)
    elif mask_type == "tail":
        for idx, (img, path, padding, hw_og_dim) in enumerate(tqdm(inf_loader, position=0, leave=True)):
            img = img.float().to(device)
            y_pred = model(img)
            for img, pred, pad, og, path in zip(img, y_pred, padding, hw_og_dim, path):
                  left, top, right, bottom = pad.tolist()
                  orig_w, orig_h  = og.tolist()
                  # generate mask 
                  mask = gen_original_dimension_mask(
                      pred_mask = pred,
                      og_dimensions = (orig_w, orig_h),
                      padding = (left, top, right, bottom),
                      cellprob_threshold=0.5)
                  Image.fromarray(mask).save(path.replace(".png", "_mask.png"))
                  if np.max(mask) > 254 and os.path.exists(path.replace(".png", "_mask.png")):
                      print("\nSuccessfully saved mask for {os.path.basename(path)}")
    else:
        raise ValueError("mask_type needs to be hspc or tail: {mask_type}")
