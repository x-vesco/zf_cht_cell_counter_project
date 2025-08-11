import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import os

from skimage.draw import ellipse
from skimage.measure import label, regionprops, regionprops_table
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import area_opening, area_closing, remove_small_objects
from skimage.transform import rotate
from skimage.io import imread

import matplotlib.pyplot as plt
from torchvision.transforms import GaussianBlur
from PIL import Image
import torchvision.transforms.functional as TF

img = Image.open(os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root/B3_10uM_ibrutinib_20x_11082024_red.png")).convert("RGB")

kernal_sizes =  [1,3,5,7]
for i, kernal_size in enumerate(kernal_sizes):
    blurred = GaussianBlur(kernel_size=kernal_size, sigma=1)(TF.to_tensor(img)).permute(1,2,0)
    plt.imshow(blurred)
    plt.title(f"KS = {kernal_size}")
    plt.show()
    plt.close()



def image_proc_for_cht_seg(image_path, mask_path, cht_final_dim = 1040, print_img = False):
  """
  image_path (str): image that will be rotated and cropped for cht segmentation
  mask_path (str): mask used to find cht and cropping
  cht_final_dim (int): desired dimension for cht segmentation
  """
  # label connected components in the binary image
  mask_image = imread(mask_path, as_gray=True)
  labels = label(mask_image)
  
  # compute region properties for each object using regionprops
  regions = regionprops(labels)
  
  if regions:
    
    img = Image.open(image_path)
    img_np = np.array(img)
    img_grey = img.convert('L')
    img_np_grey = np.array(img_grey)
    
    ## basically, here we are first smoothing out image 
    z = gaussian(img_np_grey, sigma = 2) 
    x = threshold_otsu(z) ## applying thresholding
    bw = z > x ## creating binary mask
    bw = area_closing(bw, area_threshold = 100) ## closing
    bw = remove_small_objects(bw, min_size = 20) ## removing any small images
    labels_fish = label(bw)
    regions_fish = regionprops(labels_fish)
    poss_fish_body = max(regions_fish, key=lambda r: r.area)
  
    ## calculate centroid of fish 
    y_fish, x_fish = poss_fish_body.centroid
    
    ## find the largest region of cht 
    largest_region = max(regions, key=lambda r: r.area)
    
    ## calculate centroid of cht mask
    y_mask, x_mask = largest_region.centroid
    
    ## orientation of the largest obj of cht mask
    mask_orientation = largest_region.orientation

    
    ## getting vector between y and x centroids
    delta_centroid_y = y_mask - y_fish
    delta_centroid_x = x_mask - x_fish
    
    ## orientation is in radians, ranging from -pi/2 to pi/2 counter-clockwise
    ## first possibility of an orientation change    
    if delta_centroid_y >= 0:
        rot_angle = 90-np.degrees(mask_orientation)
    elif delta_centroid_y < 0:
        rot_angle = 270-np.degrees(mask_orientation)
    else:
      print("Diff between centroids was not valid number")
      
    print(f"rot angle:{rot_angle}")
      
    ## rotate   
    img_np_rot = rotate(img_np, rot_angle, center = (x_mask, y_mask), resize=False)
    mask_image_rot = rotate(mask_image, rot_angle, center = (x_mask, y_mask), resize=False)
    
    ## getting height and width for new image
    height_img, width_img, chan_img = img_np_rot.shape


    # label connected components in the binary image
    labels_rot = label(mask_image_rot)
    # compute region properties for each object using regionprops
    regions_rot = regionprops(labels_rot)
    ## find the largest region of cht 
    cht_region_rot = max(regions_rot, key=lambda r: r.area)

    minr, minc, maxr, maxc = cht_region_rot.bbox
    center_r = (minr+maxr)//2
    center_c = (minc+maxc)//2

    ## bounding box dimensions dealing with sizing issues
    half_cht_dim = cht_final_dim // 2
    bb_minr = center_r - half_cht_dim
    bb_maxr = center_r + half_cht_dim
    ## now for columns
    bb_minc = center_c - half_cht_dim
    bb_maxc = center_c + half_cht_dim
    
    if bb_minr < 0:
      bb_minr = 0
      pad_minr = -bb_minr
    else:
      pad_minr = 0
    
    if bb_maxr > height_img:
      bb_maxr = height_img
      pad_maxr = bb_maxr - height_img
    else:
      pad_maxr = 0
    
    if bb_minc < 0:
      bb_minc = 0
      pad_minc = -bb_minc
    else:
      pad_minc = 0
    
    if bb_maxc > width_img:
      bb_maxc = width_img
      pad_maxc = bb_maxc - width_img
    else:
      pad_maxc = 0
    
    ## creating bounding box crop images and masks
    crop_img = img_np_rot[bb_minr:bb_maxr, bb_minc:bb_maxc]
    crop_mask = mask_image_rot[bb_minr:bb_maxr, bb_minc:bb_maxc]
    
    ##pad_width=((2, 1), (3, 2)) specifies padding:
    ##2 rows at the top, 1 at the bottom.
    ##3 columns on the left, 2 on the right.
    ## adding on padding if do not fit desired dimensions 
    crop_mask = np.pad(crop_mask, ((pad_maxr, pad_minr), (pad_minc, pad_maxc)), mode = 'constant')
    
    
    print(f"BOX is going to be {bb_minr}, {bb_maxr}, {bb_minc}, {bb_maxc}")
    
    diff_column_cht = maxc-minc
    print(f"The diff col is {diff_column_cht}")
    
    if print_img == True:
      ## printing out max size to see what greatest dim needs to be 
      gx = (bb_minc, bb_maxc, bb_maxc, bb_minc, bb_minc)
      gy = (bb_minr, bb_minr, bb_maxr, bb_maxr, bb_minr)
      bx = (minc, maxc, maxc, minc, minc)
      by = (minr, minr, maxr, maxr, minr)
      
      ## print if want to see masks and corresponding images
      fig, ax = plt.subplots()
      ax.imshow(img_np)
      plt.show()
      plt.close()
      
      ## print if want to see masks and corresponding images
      fig, ax = plt.subplots()
      ax.plot(x_fish, y_fish, '-r+')
      ax.plot(x_mask, y_mask, 'bo')
      ax.imshow(bw, cmap = "gray")
      plt.show()
      plt.close()

      ## print if want to see masks and corresponding images
      fig, ax = plt.subplots()
      ax.plot(bx, by, '-b', linewidth=2.5)
      ax.plot(gx, gy, '-g', linewidth=2.5)
      ax.imshow(img_np_rot)
      plt.show()
      plt.close()
  
root_dir = '/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root'

all_files = os.listdir(root_dir)
root_names = list(set(
    f.split("_mask.png")[0] if f.endswith("_mask.png") 
    else f.split(".json")[0] if f.endswith(".json") 
    else f.split(".tif")[0] if f.endswith(".tif") 
    else None
    for f in all_files
    if f.endswith("_mask.png") or f.endswith(".json") or f.endswith(".tif")
))

for root_name in root_names:
    # Build full paths for the image and mask
    img_path = os.path.join(root_dir, f"{root_name}.png")
    mask_path = os.path.join(root_dir, f"{root_name}_mask.png")
    
    # Check if both files exist
    if os.path.exists(img_path) and os.path.exists(mask_path):
        # Only run the function if both the image and mask exist
        image_proc_for_cht_seg(img_path, mask_path, cht_final_dim = 1200, print_img = True)
    else:
        # Inform the user about which file is missing
        if not os.path.exists(img_path):
            print(f"Image does not exist: {img_path}")
        if not os.path.exists(mask_path):
            print(f"Mask does not exist: {mask_path}")




