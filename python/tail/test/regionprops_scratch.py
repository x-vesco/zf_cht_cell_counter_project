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
    poss_fish_body = max(regions_fish, key=lambda r: r.area) ## getting object with largest area
  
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
    crop_and_pad_mask = np.pad(crop_mask, ((pad_maxr, pad_minr), (pad_minc, pad_maxc)), mode = 'constant')
    crop_and_pad_img = np.pad(crop_img, ((pad_maxr, pad_minr), (pad_minc, pad_maxc), (0,0)), mode = 'constant')

    shape_crop_pad_mask = crop_and_pad_mask.shape
    shape_crop_pad_img = crop_and_pad_img.shape
    print(f"image has dimensions {shape_crop_pad_mask} \n mask has dimensions {shape_crop_pad_img}")
    
    print(f"BOX is going to be ROW{bb_minr}:{bb_maxr} COL{bb_minc}:{bb_maxc}")
    
    diff_column_cht = maxc-minc

    if print_img == True:
      fig, axes = plt.subplots(1, 3, figsize=(20, 5), constrained_layout=True)

      ## printing out max size to see what greatest dim needs to be 
      gx = (bb_minc, bb_maxc, bb_maxc, bb_minc, bb_minc)
      gy = (bb_minr, bb_minr, bb_maxr, bb_maxr, bb_minr)
      bx = (minc, maxc, maxc, minc, minc)
      by = (minr, minr, maxr, maxr, minr)
      
      ## print if want to see masks and corresponding images
      plt.subplot(1,3,1)
      plt.imshow(img_np)
      
      ## print if want to see masks and corresponding images
      plt.subplot(1,3,2)
      plt.plot(x_fish, y_fish, '-r+')
      plt.plot(x_mask, y_mask, 'bo')
      plt.imshow(bw, cmap = "gray")

      ## print if want to see masks and corresponding images
      plt.subplot(1,3,3)
      plt.plot(bx, by, '-b', linewidth=2.5)
      plt.plot(gx, gy, '-g', linewidth=2.5)
      plt.imshow(img_np_rot)
      plt.show()    
      return(fig)
  


# # add this import so we can explicitly display figures
# from IPython.display import display
# 
# root_dir = '/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images/test'
# 
# all_files = os.listdir(root_dir)
# root_names = list(set(
#     f.split("_mask.png")[0] if f.endswith("_mask.png") 
#     else f.split(".json")[0] if f.endswith(".json") 
#     else f.split(".tif")[0] if f.endswith(".tif") 
#     else None
#     for f in all_files
#     if f.endswith("_mask.png") or f.endswith(".json") or f.endswith(".tif")
# ))
# 
# 
# for root_name in root_names:
#     img_path  = os.path.join(root_dir, f"{root_name}.png")
#     mask_path = os.path.join(root_dir, f"{root_name}_mask.png")
#     if os.path.exists(img_path) and os.path.exists(mask_path):
#         # **capture** the returned Figure…
#         image_proc_for_cht_seg(
#             img_path,
#             mask_path,
#             cht_final_dim=1200,
#             print_img=False
#         )
#     else:
#         print(f"Missing: {img_path if not os.path.exists(img_path) else mask_path}")

def dir_image_proc_cht(root_dir, cht_train_dir, print_img = True):
  """
  root_dir (str):
  In this directory we need three aspects to each image in the same directory:
    {root_file_name}.png -- RGB "raw" original dimension image
    {root_file_name}_mask.png -- interpolated predicted CHT mask
    {root_file_name}_seg.npy -- labeled cells
    
  This function will output another directory (cht_train_new) with same images but proccessed for CHT segmenation
    {cht_train_dir}/{root_file_name}.png 
    {cht_train_dir}/{root_file_name}_mask.png
    {cht_train_dir}/{root_file_name}_seg.npy
  """
  
  ## expand path 
  cht_train_dir = os.path.expanduser(cht_train_dir)
  root_dir = os.path.expanduser(root_dir)

  ## create directory if does not exist
  if not os.path.exists(cht_train_dir):
      os.makedirs(cht_train_dir)
      
  all_files = os.listdir(root_dir)
  root_names = list(set(
      f.split("_mask.png")[0] if f.endswith("_mask.png") 
      else f.split(".json")[0] if f.endswith(".json") 
      else f.split(".tif")[0] if f.endswith(".tif") 
      else None
      for f in all_files
      if f.endswith("_mask.png") or f.endswith(".json") or f.endswith(".tif")
  ))
  
  # directory to store info from regions calculation
  cht_info = {}

  for root_name in root_names:
      img_path  = os.path.join(root_dir, f"{root_name}.png")
      cht_mask_path = os.path.join(root_dir, f"{root_name}_mask.png")
      seg_cell_path = os.path.join(root_dir, f"{root_name}_seg.npy")

      if os.path.exists(img_path) and os.path.exists(cht_mask_path) and os.path.exists(seg_cell_path):
        # read seg_npy with HSPCS segmentation
        cell_seg = np.load(seg_cell_path, allow_pickle=True).item()
        cell_seg = cell_seg["masks"]
        assert isinstance(cell_seg, np.ndarray), "Variable is not a NumPy array"
  
        # label connected components in the binary image
        mask_image = imread(cht_mask_path, as_gray=True)
        labels = label(mask_image)
        
        # compute region properties for each object using regionprops
        regions = regionprops(labels)
        
        if regions:
          img = Image.open(img_path)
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
          poss_fish_body = max(regions_fish, key=lambda r: r.area) ## getting object with largest area
        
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
          cell_seg_rot = rotate(cell_seg, rot_angle, center = (x_mask, y_mask), resize=False)
          
          ## getting height and width for new image
          height_img, width_img, chan_img = img_np_rot.shape
    
          # label connected components in the binary image
          labels_rot = label(mask_image_rot)
          
          # compute region properties for each object using regionprops
          regions_rot = regionprops(labels_rot)
          
          ## find the largest region of cht 
          cht_region_rot = max(regions_rot, key=lambda r: r.area)
          
          minr, minc, maxr, maxc = cht_region_rot.bbox
          # width is limiting dimension
          width = maxc - minc

  
          cht_info[root_name] = {
              "img_path": img_path,
              "cht_mask_path": cht_mask_path,
              "seg_cell_path": seg_cell_path,
              "minr": minr,
              "minc": minc,
              "maxr": maxr,
              "maxc": maxc,
              "width": width,
              "img_np_rot": img_np_rot,
              "mask_image_rot": mask_image_rot, 
              "cell_seg_rot": cell_seg_rot
          }
    
    # Get max width across all imgs/masks
  cht_final_dim = max(info["width"] for info in cht_info.values())
  print(f"The largest bounding box dimension is {cht_final_dim}")
  half_cht_dim = cht_final_dim // 2

  for root_name in root_names:
    if root_name not in cht_info:
      continue
  
    print(f"Unpacking Variables for {root_name}")
    ## unloading all dictionary variables
    root_name_spec = cht_info[root_name]
    img_path = root_name_spec["img_path"]
    cht_mask_path = root_name_spec["cht_mask_path"]
    seg_cell_path = root_name_spec["seg_cell_path"]
    minr = root_name_spec["minr"]
    minc = root_name_spec["minc"]
    maxr = root_name_spec["maxr"]
    maxc = root_name_spec["maxc"]
    img_np_rot = root_name_spec["img_np_rot"]
    mask_image_rot = root_name_spec["mask_image_rot"]  
    cell_seg_rot = root_name_spec["cell_seg_rot"] 

    center_r = (minr+maxr)//2
    center_c = (minc+maxc)//2

    ## getting height and width for rotated image
    height_img, width_img, chan_img = img_np_rot.shape

    ## bounding box dimensions dealing with sizing issues
    bb_minr = center_r - half_cht_dim
    bb_maxr = center_r + half_cht_dim
    ## now for columns
    bb_minc = center_c - half_cht_dim
    bb_maxc = center_c + half_cht_dim
    
    # Compute padding 
    pad_minr = max(0, -bb_minr)
    pad_maxr = max(0, bb_maxr - height_img)
    pad_minc = max(0, -bb_minc)
    pad_maxc = max(0, bb_maxc - width_img)
    
    # Clip bounding box coordinates to stay inside image
    bb_minr = max(0, bb_minr)
    bb_maxr = min(height_img, bb_maxr)
    bb_minc = max(0, bb_minc)
    bb_maxc = min(width_img, bb_maxc)

    ## creating bounding box crop images and masks
    crop_img = img_np_rot[bb_minr:bb_maxr, bb_minc:bb_maxc]
    crop_mask = mask_image_rot[bb_minr:bb_maxr, bb_minc:bb_maxc]
    crop_cell_seg =  cell_seg_rot[bb_minr:bb_maxr, bb_minc:bb_maxc]
    ## pad_width=((2, 1), (3, 2)) specifies padding:
    ## 2 rows at the top, 1 at the bottom.
    ## 3 columns on the left, 2 on the right.
    ## adding on padding if do not fit desired dimensions 
    crop_and_pad_mask = np.pad(crop_mask, ((pad_minr, pad_maxr), (pad_minc, pad_maxc)), mode = 'constant')
    crop_and_pad_img = np.pad(crop_img, ((pad_minr, pad_maxr), (pad_minc, pad_maxc), (0,0)), mode = 'constant')
    crop_and_pad_cell_seg = np.pad(crop_cell_seg, ((pad_minr, pad_maxr), (pad_minc, pad_maxc)), mode = 'constant')

    shape_crop_pad_mask = crop_and_pad_mask.shape
    shape_crop_pad_img = crop_and_pad_img.shape
    shape_crop_and_pad_cell_seg = crop_and_pad_cell_seg.shape
    print(f"image has dimensions {shape_crop_pad_img} \n mask has dimensions {shape_crop_pad_mask} \n seg_npy has dimensions {shape_crop_and_pad_cell_seg} ")
    crop_and_pad_img_uint8 = (crop_and_pad_img * 255).astype(np.uint8)
    crop_and_pad_mask_uint8 = (crop_and_pad_mask * 255).astype(np.uint8)

    new_mask_path = os.path.join(cht_train_dir,root_name+'_mask.png')
    new_image_path = os.path.join(cht_train_dir,root_name+'.png')
    new_seg_npy_path = os.path.join(cht_train_dir,root_name+'_seg.npy')

    ## saving mask, image, and seg_npy to new, specified directory
    new_image_png = Image.fromarray(crop_and_pad_img_uint8, mode="RGB")
    new_mask_png = Image.fromarray(crop_and_pad_mask_uint8, mode="L")
    new_image_png.save(new_image_path)
    new_mask_png.save(new_mask_path)
    np.save(new_seg_npy_path, crop_and_pad_cell_seg)
  
    
    if print_img == True:
      fig, axes = plt.subplots(2, 2, figsize=(20, 5), constrained_layout=True)

      ## printing out max size to see what greatest dim needs to be 
      gx = (bb_minc, bb_maxc, bb_maxc, bb_minc, bb_minc)
      gy = (bb_minr, bb_minr, bb_maxr, bb_maxr, bb_minr)
      bx = (minc, maxc, maxc, minc, minc)
      by = (minr, minr, maxr, maxr, minr)
      
      ## original image
      plt.subplot(2,2,1)
      plt.imshow(img_np)
      
      ## image with center points of fish and tail
      plt.subplot(2,2,2)
      plt.plot(x_fish, y_fish, '-r+')
      plt.plot(x_mask, y_mask, 'bo')
      plt.imshow(bw, cmap = "gray")

      ## cropped and rotated image
      plt.subplot(2,2,3)
      plt.imshow(crop_and_pad_img)

      ## final mask
      plt.subplot(2,2,4)
      plt.imshow(crop_and_pad_mask,  cmap = "gray")
      plt.close() # close figure now

# add this import so we can explicitly display figures
from IPython.display import display

root_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images_original_size_masks'
cht_train_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_images_rotated_padded_by_predictions'

dir_image_proc_cht(root_dir, cht_train_dir, print_img = True)




