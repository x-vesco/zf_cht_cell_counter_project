import torch
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
import os
import copy
import random
import shutil
import zipfile
from math import atan2, cos, sin, sqrt, pi, log
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import polars as pl
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from numpy import linalg as LA
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from tqdm import tqdm
from datetime import datetime

## loading in TailDataset
from python.tail.build.a02_dataset_transformations import TailDataset
import python.tail.build.a03_unet_functions as uf


def visualize_model_predictions(root_dir, model_pth, device="cpu", num_samples=20, batch_size = 4):
 """
 Visualize model predictions on test data.

 Args:
     root_dir (DataLoader): root_dir where test images will be taken from
      *** root_dir/test is where images are from****
     model_pth (str): Path to the trained model checkpoint.
     device (str): Device to run inference on ("cpu" or "cuda").
     num_samples (int): Number of samples to visualize.
 """
 # need expanded path
 root_dir = os.path.expanduser(root_dir)
 model_pth = os.path.expanduser(model_pth)

 model_name = os.path.basename(model_pth)
 model_name_list = model_name.split('_')
 rgb_to_grey, aug_type, month_train, day_train, year_train, *end_path = model_name_list
 
 # create the test dataset / loader
 test_dataset = TailDataset(
    root_path=root_dir,
    aug_type=aug_type,
    dataset_type="test",  # specifically for test data
    train_transform=False  # no augmentations for test
 )
  
 test_loader = DataLoader(
      test_dataset,
      batch_size=batch_size,
      shuffle=False)
 
 # load the model
 model = uf.UNet(in_channels=3, num_classes=1, rgb_to_grey = rgb_to_grey).to(device)  # unet needs to be imported
 
 model.load_state_dict(torch.load(model_pth, map_location=device))
 model.eval()  # set to evaluation mode

 count = 0  # initialize count to track the number of samples
 probs_np = []
 mask_true_np = []
 # iterate over test_loader batches
 for img_batch, mask_batch, image_path, padding, hw in test_loader:
     batch_size = img_batch.size(0)  # Number of images in batch
     img_batch = img_batch.to(device)
     mask_batch = mask_batch.to(device)
     

     # predict mask without gradients
     with torch.no_grad():
         pred_mask_batch = model(img_batch)  # Forward pass
         pred_mask_batch = torch.sigmoid(pred_mask_batch)  # Apply sigmoid activation
         prob = pred_mask_batch.cpu().numpy().ravel()
         probs_np.extend(prob)
         mask_true_np.extend(mask_batch.cpu().numpy().ravel())
         pred_mask_batch = (pred_mask_batch > 0.5).float()  # Binarize predictions

     # plot original image and mask overlay in the SAME figure
     for j in range(batch_size):
         if count >= num_samples:
             return  # stop when num_samples images have been visualized

         count += 1  # increment count

         # convert tensors to numpy arrays
         image = img_batch[j].cpu().permute(1, 2, 0).numpy()  # Original Image
         pred_mask_np = pred_mask_batch[j].cpu().squeeze().numpy()  # Predicted Mask
         gt_mask_np = mask_batch[j].cpu().squeeze().numpy()  # Ground Truth Mask

         # create an RGB overlay mask
         overlay = np.zeros((pred_mask_np.shape[0], pred_mask_np.shape[1], 3), dtype=np.uint8)

         # define colors
         color_pred = [0, 0, 255]      # Blue for prediction only
         color_gt = [0, 255, 0]        # Green for ground truth only
         color_overlap = [255, 255, 0] # Yellow for overlap (both masks)

         # apply colors based on mask values
         overlay[(pred_mask_np == 1) & (gt_mask_np == 1)] = color_overlap  # Overlap → Yellow
         overlay[(pred_mask_np == 1) & (gt_mask_np == 0)] = color_pred     # Prediction only → Blue
         overlay[(pred_mask_np == 0) & (gt_mask_np == 1)] = color_gt       # Ground truth only → Green

         # PLOT BOTH IMAGES IN ONE FIGURE (SUPER TIGHT)
         fig, axes = plt.subplots(1, 2, figsize=(4, 2))  # Reduce width for tight layout

         # Original Image (Left)
         axes[0].imshow(image)
         axes[0].set_title("Original Image")
         axes[0].axis("off")

         # Mask Overlay (Right)
         axes[1].imshow(image)  # show  original image underneath
         axes[1].imshow(overlay, alpha=0.5)  # overlay the masks with transparency
         axes[1].set_title("Mask Overlap")
         axes[1].axis("off")

         # Reduce spacing for a tight layout
         plt.subplots_adjust(wspace=0.01, hspace=0.01)  # Reduce space between subplots
         plt.tight_layout(pad=0)  # Remove extra padding
         plt.show()


# using on our test images for chem screen

chem_screen_dir = '/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images'
chem_screen_model = '/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/rgb_original_05_28_2025_chem_screen_test_images_ckpt.pth'
visualize_model_predictions(chem_screen_dir, chem_screen_model, device="cpu", num_samples=20, batch_size = 4)


def visualize_printed_model_predictions(root_dir, device="cpu", num_samples=20, batch_size = 4):
 """
 Visualize model predictions on test data.

 Args:
     root_dir (DataLoader): root_dir where test images will be taken from
      *** root_dir/test is where images are from****
     model_pth (str): Path to the trained model checkpoint.
     device (str): Device to run inference on ("cpu" or "cuda").
     num_samples (int): Number of samples to visualize.
 """
 # need expanded path

 for img_batch, mask_batch, image_path, padding in test_loader:

         # convert tensors to numpy arrays
         image = img_batch[j].cpu().permute(1, 2, 0).numpy()  # Original Image
         pred_mask_np = pred_mask_batch[j].cpu().squeeze().numpy()  # Predicted Mask
         gt_mask_np = mask_batch[j].cpu().squeeze().numpy()  # Ground Truth Mask

         # create an RGB overlay mask
         overlay = np.zeros((pred_mask_np.shape[0], pred_mask_np.shape[1], 3), dtype=np.uint8)

         # define colors
         color_pred = [0, 0, 255]      # Blue for prediction only
         color_gt = [0, 255, 0]        # Green for ground truth only
         color_overlap = [255, 255, 0] # Yellow for overlap (both masks)

         # apply colors based on mask values
         overlay[(pred_mask_np == 1) & (gt_mask_np == 1)] = color_overlap  # Overlap → Yellow
         overlay[(pred_mask_np == 1) & (gt_mask_np == 0)] = color_pred     # Prediction only → Blue
         overlay[(pred_mask_np == 0) & (gt_mask_np == 1)] = color_gt       # Ground truth only → Green

         # PLOT BOTH IMAGES IN ONE FIGURE (SUPER TIGHT)
         fig, axes = plt.subplots(1, 2, figsize=(4, 2))  # Reduce width for tight layout

         # Original Image (Left)
         axes[0].imshow(image)
         axes[0].set_title("Original Image")
         axes[0].axis("off")

         # Mask Overlay (Right)
         axes[1].imshow(image)  # Show original image underneath
         axes[1].imshow(overlay, alpha=0.5)  # Overlay the masks with transparency
         axes[1].set_title("Mask Overlap")
         axes[1].axis("off")

         # Reduce spacing for a tight layout
         plt.subplots_adjust(wspace=0.01, hspace=0.01)  # Reduce space between subplots
         plt.tight_layout(pad=0)  # Remove extra padding
         plt.show()

