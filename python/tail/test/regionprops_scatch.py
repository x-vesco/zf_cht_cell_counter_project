import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from skimage.draw import ellipse
from skimage.measure import label, regionprops, regionprops_table
from skimage.transform import rotate
from skimage.io import imread

image_path = '/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images/test/D16_0.001715uM_gilteritinib_20x_10122024_red.png'
mask_patch = '/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images/test/D16_0.001715uM_gilteritinib_20x_10122024_red_mask.png'

mask_image = imread(mask_patch, as_gray=True)

# label connected components in the binary image
labels = label(mask_image)

# compute region properties for each object using regionprops
regions = regionprops(labels)

if regions:
  ## find the largest region
  largest_region = max(regions, key=lambda r: r.area)
  
  ## calculate centroid 
  y_mask, x_mask = largest_region.centroid
  ## orientation of the largest mask
  mask_orientation = largest_region.orientation
  
  ## orientation is in radians, ranging from -pi/2 to pi/2 counter-clockwise
  ## first possibility of an orientation change
  orientation_pos_a = 90-np.degrees(mask_orientation)
  orientation_pos_b = orientation_pos_a-180
  
  pos_a_rot_mask = rotate(mask_image, orientation_pos_a, center = (x_mask, y_mask), resize=False)
  pos_b_rot_mask = rotate(mask_image, orientation_pos_b, center = (x_mask, y_mask), resize=False)
  
  labels_new_a = label(pos_a_rot_mask)
  regions_new_a = regionprops(labels_new_a)
  largest_region_new_a = max(regions_new_a, key=lambda r: r.area)
  minr_a, minc_a, maxr_a, maxc_a = largest_region_new_a.bbox
  labels_new_b = label(pos_b_rot_mask)
  regions_new_b = regionprops(labels_new_b)
  largest_region_new_b = max(regions_new_b, key=lambda r: r.area)
  minr_b, minc_b, maxr_b, maxc_b = largest_region_new_b.bbox
  
  fig, ax = plt.subplots()
  ax.imshow(pos_a_rot_mask, cmap=plt.cm.gray)
  plt.show()
  fig, ax = plt.subplots()
  ax.imshow(pos_b_rot_mask, cmap=plt.cm.gray)
  plt.show()

  img = Image.open(image_path).convert('L') 


