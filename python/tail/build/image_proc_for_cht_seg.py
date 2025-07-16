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

import a04_utils as utils

def find_img_strides(img_width, patch_height, min_prop_overlap):
    n_patches_dbl = (img_width - patch_height) / (patch_height * (1 - min_prop_overlap)) + 1
    print("n_patches_dbl:", n_patches_dbl)

    n_patches = int(np.ceil(n_patches_dbl))
    print("n_patches:", n_patches)

    real_overlap = 1 - (img_width - patch_height) / (patch_height * (n_patches - 1))
    stride = (1 - real_overlap) * patch_height
    print("stride:", stride)

    starts = np.arange(0, img_width - patch_height + 1, stride).astype(int)
    ends = starts + patch_height
    
    return list(zip(starts, ends))

def create_crops(img, 
                 mask, 
                 seg_npy, 
                 root_name, 
                 stride_pairs, 
                 patch_height, 
                 center_r, 
                 center_c, 
                 cht_final_dim, 
                 patch_dir):
    half_cht_dim = cht_final_dim // 2
    half_patch_dim = patch_height // 2
    ## bounding box dimensions dealing with sizing issues
    bb_minr = center_r - half_patch_dim
    bb_maxr = center_r + half_patch_dim
    ## now for columns
    bb_minc = center_c - half_cht_dim
    bb_maxc = center_c + half_cht_dim
    
    # Compute padding 
    pad_minr = max(0, -bb_minr)
    pad_maxr = max(0, bb_maxr - img.shape[0])
    pad_minc = max(0, -bb_minc)
    pad_maxc = max(0, bb_maxc - img.shape[1])
    
    # Clip bounding box coordinates to stay inside image
    bb_minr = max(0, bb_minr)
    bb_maxr = min(img.shape[0], bb_maxr)
    bb_minc = max(0, bb_minc)
    bb_maxc = min(img.shape[1], bb_maxc)

    ## creating bounding box crop images and masks
    crop_img = img[bb_minr:bb_maxr, bb_minc:bb_maxc]
    crop_mask = mask[bb_minr:bb_maxr, bb_minc:bb_maxc]
    crop_cell_seg =  seg_npy[bb_minr:bb_maxr, bb_minc:bb_maxc]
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
    
    assert shape_crop_pad_mask == shape_crop_and_pad_cell_seg, \
        f"Shape mismatch: mask {shape_crop_pad_mask} vs seg {shape_crop_and_pad_cell_seg}"

    for idx, p in enumerate(stride_pairs):
        patch_img = crop_and_pad_img[:, p[0]:p[1], :] 
        patch_mask = crop_and_pad_mask[:, p[0]:p[1]]
        patch_seg_npy =  crop_and_pad_cell_seg[:, p[0]:p[1]]
        
        patch_img_uint8 = (patch_img * 255).astype(np.uint8)
        if np.max(patch_mask) < 1.00001:
            patch_mask = (patch_mask * 255).astype(np.uint8)
        
        new_mask_path = os.path.join(patch_dir,f"{root_name}_p{idx}_mask.png")
        new_image_path = os.path.join(patch_dir,f"{root_name}_p{idx}.png")
        new_seg_npy_path = os.path.join(patch_dir,f"{root_name}_p{idx}_seg.npy")

        ## saving mask, image, and seg_npy to new, specified directory
        patch_img_png = Image.fromarray(patch_img_uint8, mode="RGB")
        patch_mask_png = Image.fromarray(patch_mask, mode="L")
        patch_img_png.save(new_image_path)
        patch_mask_png.save(new_mask_path)
        np.save(new_seg_npy_path, patch_seg_npy)
        

def dir_image_proc_cht(root_dir, 
                      cht_train_dir, 
                      patch_dir = None, 
                      patch_height = None, 
                      print_img = True, 
                      create_weight_maps = True):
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

  if not os.path.exists(cht_train_dir):
      cht_train_dir = os.path.expanduser(cht_train_dir)
  if not os.path.exists(root_dir):
      root_dir = os.path.expanduser(root_dir)
  if not os.path.exists(patch_dir):
      patch_dir = os.path.expanduser(patch_dir)


  ## create directory if does not exist
  if not os.path.exists(cht_train_dir):
      os.makedirs(cht_train_dir)
  
  if patch_dir is not None and not os.path.exists(patch_dir):
      os.makedirs(patch_dir)
    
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
          mask_image_rot = rotate(mask_image, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(mask_image.dtype)
          cell_seg_rot = rotate(cell_seg, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(cell_seg.dtype)
          print("Before rotation:", np.unique(mask_image))
          print("After rotation:", np.unique(mask_image_rot))
          print("Before rotation:", np.unique(cell_seg))
          print("After rotation:", np.unique(cell_seg_rot))
          
          ## getting height and width for new image
          height_img, width_img, chan_img = img_np_rot.shape
    
          # label connected components in the binary image
          labels_rot = label(mask_image_rot)
          
          # compute region properties for each object using regionprops
          regions_rot = regionprops(labels_rot)
          
          ## find the largest region of cht 
          cht_region_rot = max(regions_rot, key=lambda r: r.area)
          
          minr, minc, maxr, maxc = cht_region_rot.bbox
          
          # width is limiting dimension -- height needed for crops 
          width = maxc - minc
          height = maxr - minr
  
          cht_info[root_name] = {
              "img_path": img_path,
              "cht_mask_path": cht_mask_path,
              "seg_cell_path": seg_cell_path,
              "minr": minr,
              "minc": minc,
              "maxr": maxr,
              "maxc": maxc,
              "width": width,
              "height": height,
              "img_np_rot": img_np_rot,
              "mask_image_rot": mask_image_rot, 
              "cell_seg_rot": cell_seg_rot
          }
    
    # Get max width across all imgs/masks
  cht_final_dim = max(info["width"] for info in cht_info.values())
  print(f"The largest bounding box dimension is {cht_final_dim}")
  
  ## height for bounding box of images
  heights = np.array([info["height"] for info in cht_info.values()])
  print(f"heights {heights}")
  three_qr = np.percentile(heights, 75)
  one_qr = np.percentile(heights, 25)
  iqr = three_qr - one_qr
  non_outliers = heights[heights <= (three_qr + (iqr*1.5))]
  print(non_outliers)
  max_non_out_height = np.max(non_outliers) ## max non-outlier height
  max_sqr = (math.ceil(max_non_out_height / 16)) * 16
  print(f"The largest bounding box dimension is {cht_final_dim}")
  print(f"If using patches will be {max_sqr}x{max_sqr}")
  half_cht_dim = cht_final_dim // 2

  half_cht_dim = cht_final_dim // 2

  if patch_dir is not None:
      if patch_height is None:
          stride_pairs = find_img_strides(img_width = cht_final_dim, patch_height = max_sqr, min_prop_overlap = 0.25)
      else:
          stride_pairs = find_img_strides(img_width = cht_final_dim, patch_height = patch_height, min_prop_overlap = 0.25)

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
  
      if patch_dir is not None:
          create_crops(img = img_np_rot, 
                      mask = mask_image_rot, 
                      seg_npy = cell_seg_rot, 
                      root_name = root_name, 
                      stride_pairs = stride_pairs, 
                      patch_height = max_sqr, 
                      center_r = center_r, 
                      center_c = center_c, 
                      cht_final_dim = cht_final_dim,
                      patch_dir = patch_dir)
  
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
      if np.max(crop_and_pad_mask) < 1.00001:
          crop_and_pad_mask = (crop_and_pad_mask * 255).astype(np.uint8)
  
      new_mask_path = os.path.join(cht_train_dir,root_name+'_mask.png')
      new_image_path = os.path.join(cht_train_dir,root_name+'.png')
      new_seg_npy_path = os.path.join(cht_train_dir,root_name+'_seg.npy')
  
      ## saving mask, image, and seg_npy to new, specified directory
      new_image_png = Image.fromarray(crop_and_pad_img_uint8, mode="RGB")
      new_mask_png = Image.fromarray(crop_and_pad_mask, mode="L")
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
          plt.show()
  
  print("All patches seg_npy and image patches have been produced")
  if create_weight_maps and patch_dir is not None:
      chosen_weight = utils.compute_pos_weight(patch_dir, 
                                              mask_type = "hspc", 
                                              mask_suffix = "_seg.npy", 
                                              squareroot = True)
      avg_diam = utils.calc_average_cell_diameter(patch_dir,
                                                 simp_npy = True, 
                                                 cell_ext = "_seg.npy") 
      utils.make_and_save_weights(patch_dir,  
                                  simp_npy = True, 
                                  sigma=avg_diam, 
                                  maximum=chosen_weight, 
                                  print_img=False, 
                                  cell_ext = "_seg.npy", 
                                  new_ext = "_weight.npy")
  
  ## needed if looking to have model with same patch size     
  return(max_sqr)

# # add this import so we can explicitly display figures
# from IPython.display import display

## example training setup if using masks truths that are from inference 
# root_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images_original_size_masks'
# cht_train_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_images_rotated_padded_by_predictions'
# patch_dir  =  '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_hspcs_patches_all'
# dir_image_proc_cht(root_dir = root_dir, cht_train_dir = cht_train_dir, patch_dir = patch_dir, print_img = False)




