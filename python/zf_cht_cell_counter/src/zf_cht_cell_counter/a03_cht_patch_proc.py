import math
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
import os
import re
from datetime import datetime
from skimage.draw import ellipse
from skimage.measure import label, regionprops, regionprops_table
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import area_opening, area_closing, remove_small_objects
from skimage.transform import rotate
from skimage.io import imread
from typing import Union, Tuple, Optional
from torchvision.io import decode_image, ImageReadMode
from pathlib import Path

from . import a04_utils as utils
from .a02_dataset_transformations import path_to_np_rgbconv
from .a08_io_utils import proccess_global_norm_patches

def plot_patch_boxes(ax, stride_pairs, patch_height, cht_final_dim, alpha=0.5):
    y0 = (cht_final_dim - patch_height) // 2
    
    # Choose a categorical colormap with enough distinct colors
    cmap = plt.get_cmap("tab20") 
    colors = [cmap(i / max(1, len(stride_pairs)-1)) for i in range(len(stride_pairs))]
    
    for idx, (start_x, end_x) in enumerate(stride_pairs):
        ax.add_patch(Rectangle(
            (start_x, y0),
            end_x - start_x,
            patch_height,
            fill=False,
            lw=1,
            edgecolor=colors[idx],
            alpha=alpha
        ))

def find_img_strides(img_width,
                    patch_height,
                    min_prop_overlap = None,
                    n_patches = None):
    if min_prop_overlap is None and n_patches is None:
        raise ValueError("Either min_prop_overlap or n_patches needs to be defined")
    if n_patches is None:
        n_patches_dbl = (img_width - patch_height) / (patch_height * (1 - min_prop_overlap)) + 1
        n_patches = int(np.ceil(n_patches_dbl))
        print("n_patches:", n_patches)

    real_overlap = 1 - (img_width - patch_height) / (patch_height * (n_patches - 1))
    stride = (1 - real_overlap) * patch_height
    print("stride:", stride)

    starts = np.arange(0, img_width - patch_height + 1, stride).astype(int)
    ends = starts + patch_height

    return list(zip(starts, ends))


def to_uint8_for_pil(x: np.ndarray) -> np.ndarray:
    """
    Returns a numpy array ready for PIL.Image.fromarray:
      - grayscale: (H, W) uint8
      - RGB:       (H, W, 3) uint8
    Accepts:
      - (H,W), (H,W,1), (H,W,3)
      - float in 0..1 OR values already in 0..255
    """

    # squeeze 1 dim
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]

    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got {x.shape}")

    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]

    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got {x.shape}")

    # If RGBA, drop alpha
    if x.ndim == 3 and x.shape[-1] == 4:
        x = x[..., :3]

    # convert to uint8 -- based on highest dimension
    if x.dtype != np.uint8:
        x = x.astype(np.float32, copy=False)
        mx = float(x.max()) if x.size else 0.0
        if mx <= 1.5:          # assume 0-1, converting
            x = np.clip(x, 0.0, 1.0) * 255.0
        else:                  # assume 0-255, stay
            x = np.clip(x, 0.0, 255.0)
        x = x.astype(np.uint8)

    if x.ndim == 3:
        if x.shape[-1] != 3:
            raise ValueError(f"Expected last dim 3 for RGB, got {x.shape}")
    return x

def create_crops(img, 
                 mask, 
                 seg_npy, 
                 root_name, 
                 stride_pairs, 
                 patch_height, 
                 center_r, 
                 center_c, 
                 cht_final_dim, 
                 patch_dir, 
                 aug_type: Optional[str] = None,
                 rgb_to_grey: Optional[str] = None):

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
    ## pad_width=((2, 1), (3, 2)) specifies padding:
    ## 2 rows at the top, 1 at the bottom.
    ## 3 columns on the left, 2 on the right.
    ## adding on padding if do not fit desired dimensions 
    crop_and_pad_mask = np.pad(crop_mask, ((pad_minr, pad_maxr), (pad_minc, pad_maxc)), mode = 'constant')
    if crop_img.ndim == 2: ## greyscale
        pad_width = ((pad_minr, pad_maxr),
                     (pad_minc, pad_maxc))
    elif crop_img.ndim == 3: ## color  pad H, W, but not channels
        pad_width = ((pad_minr, pad_maxr),
                     (pad_minc, pad_maxc),
                     (0, 0))
    else:
        raise ValueError(f"Expected 2D or 3D crop_img, got shape {crop_img.shape}")
    ## now actually pad
    crop_and_pad_img = np.pad(crop_img, pad_width, mode="constant")
    
    normalize_crop_pad_img = None
    do_global_norm = (
        aug_type is not None
        and ("normalize" in aug_type)
        and ("global" in aug_type)
    )
    if do_global_norm:
        if rgb_to_grey is None:
            raise ValueError("rgb_to_grey must be specified if using global normalization")
        norm_t = proccess_global_norm_patches(
            img_np=crop_and_pad_img,
            mask_np=crop_and_pad_mask,
            root_name=root_name,
            aug_type=aug_type,
            rgb_to_grey=rgb_to_grey,
            patch_dir=patch_dir,
        )
        norm_np = norm_t.detach().cpu().numpy()  # CHW
        if norm_np.ndim != 3:
            raise ValueError(f"Expected CHW tensor from proccess_global_norm_patches, got shape {norm_np.shape}")
        if norm_np.shape[0] == 1:
            normalize_crop_pad_img = norm_np[0]  # HW
        else:
            normalize_crop_pad_img = np.transpose(norm_np, (1, 2, 0))  # HWC

    if seg_npy is not None:
        crop_cell_seg =  seg_npy[bb_minr:bb_maxr, bb_minc:bb_maxc]
        crop_and_pad_cell_seg = np.pad(crop_cell_seg, ((pad_minr, pad_maxr), (pad_minc, pad_maxc)), mode = 'constant')
        assert crop_and_pad_mask.shape == crop_and_pad_cell_seg.shape, \
            f"Shape mismatch: mask {crop_and_pad_mask.shape} vs seg {crop_and_pad_cell_seg.shape}"

    for idx, p in enumerate(stride_pairs):
        patch_suffix = f"_p{idx:02d}"
        if crop_and_pad_img.ndim == 2: ## greyscale
            patch_img = crop_and_pad_img[:, p[0]:p[1]] 
        elif crop_and_pad_img.ndim == 3: ## color pad H, W, but not channels
            patch_img = crop_and_pad_img[:, p[0]:p[1], :] 
        else:
            raise ValueError(f"Expected 2D or 3D crop_img, got shape {crop_img.shape}")
          
        patch_mask = crop_and_pad_mask[:, p[0]:p[1]]
        stride_patch_dc = patch_height - (p[1] - p[0])
        if stride_patch_dc > 0: ## patch right side with 0s if that disconnect
          
            if patch_img.ndim == 2: ## greyscale
                patch_img = np.pad(patch_img, ((0, 0), (0, stride_patch_dc)), mode='constant')
            elif patch_img.ndim == 3: ## color pad H, W, but not channels
                patch_img = np.pad(patch_img, ((0, 0), (0, stride_patch_dc), (0, 0)), mode='constant')
            else:
                raise ValueError(f"Expected 2D or 3D crop_img, got shape {crop_img.shape}")

            patch_mask = np.pad(patch_mask, ((0, 0), (0, stride_patch_dc)), mode='constant')

        
        if seg_npy is not None:
            patch_seg_npy =  crop_and_pad_cell_seg[:, p[0]:p[1]]
            if stride_patch_dc > 0: ## adding to right for these images also 
                patch_seg_npy = np.pad(patch_seg_npy, ((0, 0), (0, stride_patch_dc)), mode='constant')
            new_seg_npy_path = os.path.join(patch_dir,f"{root_name}{patch_suffix}_seg.npy")
            np.save(new_seg_npy_path, patch_seg_npy)
            
        # save normalized patch too (CHT-global normalization)
        if normalize_crop_pad_img is not None:
            if normalize_crop_pad_img.ndim == 2:
                patch_norm = normalize_crop_pad_img[:, p[0]:p[1]]
            else:  ## rgb images!!
                patch_norm = normalize_crop_pad_img[:, p[0]:p[1], :]
        
            if stride_patch_dc > 0:
                if patch_norm.ndim == 2:
                    patch_norm = np.pad(patch_norm, ((0, 0), (0, stride_patch_dc)), mode="constant")
                else:
                    patch_norm = np.pad(patch_norm, ((0, 0), (0, stride_patch_dc), (0, 0)), mode="constant")
            new_norm_path = os.path.join(patch_dir, f"{root_name}{patch_suffix}_norm.npy")
            np.save(new_norm_path, patch_norm)

        new_mask_path = os.path.join(patch_dir,f"{root_name}{patch_suffix}_mask.png")
        new_image_path = os.path.join(patch_dir,f"{root_name}{patch_suffix}.png")

        patch_img_uint8 = to_uint8_for_pil(patch_img) 
        patch_mask_uint8 = to_uint8_for_pil(patch_mask) 
        patch_img_png = Image.fromarray(patch_img_uint8)
        patch_mask_png = Image.fromarray(patch_mask_uint8, mode="L")
        patch_img_png.save(new_image_path)
        patch_mask_png.save(new_mask_path)
        
def dir_image_proc_cht(root_dir, 
                      cht_train_dir, 
                      aug_type: Optional[str] = None,
                      rgb_to_grey: Optional[str] = None,
                      patch_dir = None, 
                      patch_height = None, 
                      cht_final_dim = None, 
                      print_img = True, 
                      create_weight_maps = True,
                      rotation_marigin = None
                      ):
  """
  root_dir (str):
  In this directory we need three aspects to each image in the same directory:
    {root_file_name}.png -- RGB "raw" original dimension image
    {root_file_name}_mask.png -- interpolated predicted CHT mask
    OPTIONAL -- {root_file_name}_seg.npy -- labeled cells 
    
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

      if os.path.exists(img_path) and os.path.exists(cht_mask_path): 
      
          if os.path.exists(seg_cell_path):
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
            img_t = decode_image(img_path, mode=ImageReadMode.RGB)
            img_np = img_t.cpu().detach().permute(1, 2, 0).numpy()
            img_np_grey = (0.299*img_np[...,0] + 0.587*img_np[...,1] + 0.114*img_np[...,2]).astype(np.uint8)

            ## basically, here we are first smoothing out image 
            z = gaussian(img_np_grey, sigma = 2) 
            x = threshold_otsu(z) ## applying thresholding
            bw = z > x ## creating binary mask
            bw = area_closing(bw, area_threshold = 100) ## closing
            bw = remove_small_objects(bw, min_size = 20) ## removing any small images
            labels_fish = label(bw)
            
            ## to calculate centoid to rotate w/ fish comparision
            regions_fish = regionprops(labels_fish)
            h, w = img_np_grey.shape[:2]
            
            if len(regions_fish) == 0:
                y_fish, x_fish = (h / 2.0, w / 2.0)
                fish_found = False
            else:
                ## getting object with largest area
                poss_fish_body = max(regions_fish, key=lambda r: r.area) 
                ## calculate centroid of fish 
                y_fish, x_fish = poss_fish_body.centroid
                fish_found = True
                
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
            if rotation_marigin is not None:
                if (180-rotation_marigin) < rot_angle < (180+rotation_marigin):
                    if img_np.ndim == 3:
                        img_np_rot = img_np[:, ::-1, :]
                    elif img_np.ndim == 2:
                        img_np_rot  = img_np[:, ::-1]
                    else:
                        raise ValueError(f"Image Needs to have 2 or 3 channels but is {img_np.ndim}")
                      
                    mask_image_rot = mask_image[:, ::-1]
                    if os.path.exists(seg_cell_path):
                        cell_seg_rot = np.fliplr(cell_seg)
                    else:
                        cell_seg_rot = None
                elif -rotation_marigin < rot_angle < rotation_marigin or rot_angle > (360-rotation_marigin):
                    img_np_rot    = img_np
                    mask_image_rot = mask_image
                    if os.path.exists(seg_cell_path):
                        cell_seg_rot = cell_seg
                    else:
                        cell_seg_rot = None
                else:    
                    img_np_rot = rotate(img_np, rot_angle, center = (x_mask, y_mask), resize=False)
                    mask_image_rot = rotate(mask_image, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(mask_image.dtype)
                    ## make sure still have same integers as before for labelling
                    assert np.array_equal(np.sort(np.unique(mask_image)), np.sort(np.unique(mask_image_rot))), f"{img_path}\nMask Values are not equal\nBefore rotation: {np.unique(mask_image)}\nAfter rotation: {np.unique(mask_image_rot)}"
                    if os.path.exists(seg_cell_path):
                        cell_seg_rot = rotate(cell_seg, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(cell_seg.dtype)
                        orig_vals = set(np.unique(cell_seg))
                        rot_vals  = set(np.unique(cell_seg_rot))
                        diff = orig_vals.symmetric_difference(rot_vals)
                        assert ((len(diff) / len(orig_vals)) < 0.10) or (len(diff) < 10), f"At rotation: {rot_angle}, {img_path}\n Cell integers: {diff} are not found in rotated image"
                    else:
                        cell_seg_rot = None
            else:
                img_np_rot = rotate(img_np, rot_angle, center = (x_mask, y_mask), resize=False)
                mask_image_rot = rotate(mask_image, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(mask_image.dtype)
                ## make sure still have same integers as before for labelling
                assert np.array_equal(np.sort(np.unique(mask_image)), np.sort(np.unique(mask_image_rot))), f"{img_path}\nMask Values are not equal\nBefore rotation: {np.unique(mask_image)}\nAfter rotation: {np.unique(mask_image_rot)}"
                if os.path.exists(seg_cell_path):
                    cell_seg_rot = rotate(cell_seg, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(cell_seg.dtype)
                    orig_vals = set(np.unique(cell_seg))
                    rot_vals  = set(np.unique(cell_seg_rot))
                    diff = orig_vals.symmetric_difference(rot_vals)
                    assert ((len(diff) / len(orig_vals)) < 0.05 or (len(diff) < 10)), f"At rotation: {rot_angle}, {img_path}\n Cell integers: {diff} are not found in rotated image"
                else:
                    cell_seg_rot = None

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
                "full_width": int(img_np.shape[1]),
                "height": height,
                "img_np_rot": img_np_rot,
                "mask_image_rot": mask_image_rot, 
                "cell_seg_rot": cell_seg_rot,
                "x_mask": x_mask,
                "y_mask": y_mask,
                "rot_angle": rot_angle
                 }
  
  if cht_final_dim is None:  
      cht_final_dim = max(info["width"] for info in cht_info.values())
  
  print(f"The largest bounding box dimension is {cht_final_dim}")
  half_cht_dim = cht_final_dim // 2

  if patch_dir is not None:
      if patch_height is None:
            ## height for bounding box of images
          heights = np.array([info["height"] for info in cht_info.values()])
          three_qr = np.percentile(heights, 75)
          one_qr = np.percentile(heights, 25)
          iqr = three_qr - one_qr
          non_outliers = heights[heights <= (three_qr + (iqr*1.5))]
          max_non_out_height = np.max(non_outliers) ## max non-outlier height
          max_sqr = (math.ceil(max_non_out_height / 16)) * 16
          print(f"Patches dims will be {max_sqr}x{max_sqr}")
          patch_height = max_sqr
      stride_pairs = find_img_strides(img_width = cht_final_dim, patch_height = patch_height, min_prop_overlap = 0.25)

  roi_meta_rows = []   # list of dicts
  roi_meta_df = None   # make sure always exists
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
                      patch_height = patch_height, 
                      center_r = center_r, 
                      center_c = center_c, 
                      cht_final_dim = cht_final_dim,
                      patch_dir = patch_dir,
                      aug_type = aug_type,
                      rgb_to_grey = rgb_to_grey)
  
      ## getting height and width for rotated image
      height_img, width_img = img_np_rot.shape[:2]
  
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

      # see if we flipped it
      rot_angle = float(root_name_spec["rot_angle"])
      flip_lr = (
          rotation_marigin is not None
          and (180 - rotation_marigin) < rot_angle < (180 + rotation_marigin)
      )
      rot_angle_true = 0.0 if flip_lr else rot_angle

      roi_meta_rows.append({
                  "root_name": root_name,
                  "flip_lr": bool(flip_lr),
                  "rot_angle_deg": float(rot_angle_true),
                  "cx": float(root_name_spec["x_mask"]),
                  "cy": float(root_name_spec["y_mask"]),
                  "full_width": int(root_name_spec["full_width"]),  # or store in cht_info and read it
                  "center_r": int(center_r),
                  "center_c": int(center_c),
                  "patch_height": int(patch_height if patch_height is not None else cht_final_dim),
                  "cht_final_dim": int(cht_final_dim),
              })

      if cell_seg_rot is not None:
          crop_cell_seg =  cell_seg_rot[bb_minr:bb_maxr, bb_minc:bb_maxc]
          crop_and_pad_cell_seg = np.pad(crop_cell_seg, ((pad_minr, pad_maxr), (pad_minc, pad_maxc)), mode = 'constant')
          new_seg_npy_path = os.path.join(cht_train_dir,root_name+'_seg.npy')
          np.save(new_seg_npy_path, crop_and_pad_cell_seg)

      ## creating bounding box crop images and masks
      crop_img = img_np_rot[bb_minr:bb_maxr, bb_minc:bb_maxc]
      crop_mask = mask_image_rot[bb_minr:bb_maxr, bb_minc:bb_maxc]
      ## pad_width=((2, 1), (3, 2)) specifies padding:
      ## 2 rows at the top, 1 at the bottom.
      ## 3 columns on the left, 2 on the right.
      ## adding on padding if do not fit desired dimensions 
      crop_and_pad_mask = np.pad(crop_mask, ((pad_minr, pad_maxr), (pad_minc, pad_maxc)), mode = 'constant')
      
      if crop_img.ndim == 2: ## greyscale
          pad_width = ((pad_minr, pad_maxr),
                       (pad_minc, pad_maxc))
      elif crop_img.ndim == 3: ## color  pad H, W, but not channels
          pad_width = ((pad_minr, pad_maxr),
                       (pad_minc, pad_maxc),
                       (0, 0))
      else:
          raise ValueError(f"Expected 2D or 3D crop_img, got shape {crop_img.shape}")
      ## now actually pad
      crop_and_pad_img = np.pad(crop_img, pad_width, mode="constant")

      new_mask_path = os.path.join(cht_train_dir,root_name+'_mask.png')
      new_image_path = os.path.join(cht_train_dir,root_name+'.png')
  
      ## saving mask, image, and seg_npy to new, specified directory
      crop_and_pad_img_uint8 = to_uint8_for_pil(crop_and_pad_img) 
      crop_and_pad_mask_uint8 = to_uint8_for_pil(crop_and_pad_mask) 
      
      new_image_png = Image.fromarray(crop_and_pad_img_uint8)
      new_mask_png = Image.fromarray(crop_and_pad_mask_uint8, mode="L")
      new_image_png.save(new_image_path)
      new_mask_png.save(new_image_path.replace(".png", "_mask.png"))
      
      if print_img:
          fig, axes = plt.subplots(1, 3, figsize=(20, 5), constrained_layout=True)
      
          # reloading original image
          img = Image.open(img_path)
          axes[0].imshow(img_np)
          axes[0].set_title("Original Image")
          axes[0].axis('off')
      
          # 2) Fish & CHT centroids
          axes[1].imshow(bw, cmap="gray")
          axes[1].plot(x_fish, y_fish, 'r+', ms=12, mew=2, label='Fish centroid')
          axes[1].plot(x_mask, y_mask, 'bo', ms=8, mew=2, label='CHT centroid')
          axes[1].legend(loc='lower right')
          axes[1].set_title("Centroids on Body Mask")
          axes[1].axis('off')
      
          # 3) Cropped & rotated mask with patch boxes
          axes[2].imshow(crop_and_pad_img)
          plot_patch_boxes(axes[2], stride_pairs, patch_height, cht_final_dim)
          axes[2].set_title("Mask with Patch Windows")
          axes[2].axis('off')
      
          # Save figure
          save_path = new_image_path.replace(".png", "_croprot.png")
          plt.savefig(save_path, dpi=300)
          plt.close(fig)

  if "roi_meta_rows" in locals() and roi_meta_rows:
      roi_meta_df = pd.DataFrame(roi_meta_rows)

  print("All patches and image patches have been produced")
  
  if create_weight_maps and patch_dir is not None:
      chosen_weight = utils.compute_pos_weight(patch_dir, 
                                              mask_type = "hspc", 
                                              mask_suffix = "_seg.npy", 
                                              squareroot = True)
      avg_diam, ratio = utils.calc_average_cell_diameter(patch_dir,
                                                         cell_ext = "_seg.npy") 
      utils.make_and_save_weights(patch_dir,  
                                  sigma=avg_diam, 
                                  maximum=chosen_weight, 
                                  print_img=False, 
                                  cell_ext = "_seg.npy", 
                                  new_ext = "_weight.npy")
      print(f"Weights have been produced with a maximum of {chosen_weight} and average cell diameter of {avg_diam}")
      
  ## needed if looking to have model with same patch size     
  return patch_height, cht_final_dim, roi_meta_df

def assemble_prob_maps(large_img_filepath: str, 
                       large_img_dir: str, 
                       target_dir: str,
                       cht_final_dim: Union[int, Tuple[int, int]],
                       patch_dir = None, 
                       validation = True,
                       ext_interest: str = "_probs.npy",
                       rgb_to_grey: str = "stdgreyconv",
                       aug_type: str = "original",
                       cutoff: Optional[int] = None):

    if patch_dir is None:
        raise ValueError("patch_dir must be provided")

    def max_dim_pad(arr):
        """
        Pad a 2D or 3D array to a square of side max(H,W), padding bottom/right.
        - fill= 0 of arr.dtype (typed zero)
        - fill in {'min','max','mean','median'}: computed from arr, cast to arr.dtype
        - fill = scalar: cast to arr.dtype
        """
        if arr.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D array, got ndim={arr.ndim}")
        H, W = arr.shape[:2]
        if H == W:
            return arr
        T = max(H, W)
        pad_h = T - H
        pad_w = T - W
        pads = ((0, pad_h), (0, pad_w)) if arr.ndim == 2 else ((0, pad_h), (0, pad_w), (0, 0))
        fill_value = arr.dtype.type(0)  # typed zero
        return np.pad(arr, pads, mode='constant', constant_values=fill_value)
     
    os.makedirs(target_dir, exist_ok = True)
    
    patches = sorted(os.listdir(patch_dir))
    large_img_rootname = large_img_filepath.replace(".png", "")

    def _patch_idx_for_root(name: str, root: str):
        m = re.fullmatch(rf"{re.escape(root)}_p(\d+)" + re.escape(ext_interest), name)
        if m is None:
            return None
        return int(m.group(1))

    patches = [
        nm for nm in os.listdir(patch_dir)
        if _patch_idx_for_root(nm, large_img_rootname) is not None
    ]
    patches.sort(key=lambda nm: _patch_idx_for_root(nm, large_img_rootname))
    
    ## loads in as the Inference should
    large_img_np = path_to_np_rgbconv(path=os.path.join(large_img_dir, large_img_filepath), rgb_to_grey=rgb_to_grey, aug_type=aug_type)
    ## getting height and width depending on arrangement
    H_l, W_l = (large_img_np.shape[:2] if large_img_np.ndim == 2 or large_img_np.shape[0] not in (1,3)
                else large_img_np.shape[1:3])
        
    def _resolve_final_width(cht_final_dim, cutoff, H, W) -> int:
        # int -> fixed width
        if isinstance(cht_final_dim, int):
            return cht_final_dim
        # tuple -> (low_width, high_width) depending on cutoff
        if isinstance(cht_final_dim, tuple) and len(cht_final_dim) == 2:
            low_w, high_w = cht_final_dim
            if cutoff is None:
                # if no cutoff, default to low width
                return low_w
            # choose by larger image side vs cutoff
            return high_w if max(H, W) > cutoff else low_w
        raise TypeError(f"cht_final_dim must be int or (int,int), got {type(cht_final_dim)}: {cht_final_dim}")
  
    W_final = _resolve_final_width(cht_final_dim, cutoff, H_l, W_l)
  
    patch_dims = []
    patch_paths = []
    patch_nps = []
    hspcs_mask_nps = []
    cht_seg_nps = []
    img_nps = [] ## for recreating .pngs
    img_norm_nps = [] ## for loading in images for watershed + fps
    for pth in patches:
        if pth.startswith(large_img_rootname) and pth.endswith(ext_interest):
            patch_paths.append(pth)
            img_pth = pth.replace(ext_interest, ".png")
            patch_np = np.load(os.path.join(patch_dir, pth), allow_pickle = True)
            
            img_np = np.array(Image.open(os.path.join(patch_dir, img_pth)))
            cht_seg_pth = pth.replace(ext_interest, "_mask.png")
            cht_seg_np = np.array(Image.open(os.path.join(patch_dir, cht_seg_pth)).convert("L"))
            cht_seg_np = (cht_seg_np >= 128).astype(np.uint8)
            
            ## image that is normalized according to model's augmentations
            img_norm = path_to_np_rgbconv(path=os.path.join(patch_dir, img_pth), 
                                          rgb_to_grey=rgb_to_grey, 
                                          aug_type=aug_type)
            
            ## now adding in extra dim when doing this
            if img_np.ndim == 2:
                img_np = img_np[..., None]   # -> (H, W, 1)
            elif img_np.ndim == 3:
                pass  # already good
            else:
                raise ValueError(f"Expected 2D or 3D image patch, got shape {img_np.shape}")

            # transposing if 3 dims off
            if img_norm.ndim == 3 and img_norm.shape[0] in (1, 3):
                img_norm = np.transpose(img_norm, (1, 2, 0))

            cht_seg_np =  max_dim_pad(cht_seg_np) ## make sure are HxW, where H=W
            patch_np = max_dim_pad(patch_np)
            img_np = max_dim_pad(img_np)
            img_norm = max_dim_pad(img_norm)
            cht_seg_nps.append(cht_seg_np)
            patch_nps.append(patch_np)
            img_nps.append(img_np)
            img_norm_nps.append(img_norm)
            patch_dims.append(patch_np.shape)
            if validation:
                hspcs_mask_pth = pth.replace(ext_interest, "_seg.npy")
                hspcs_mask_np = np.load(os.path.join(patch_dir, hspcs_mask_pth), allow_pickle = True)
                hspcs_mask_np = max_dim_pad(hspcs_mask_np)        
                hspcs_mask_nps.append(hspcs_mask_np)
    
    if not img_nps or not patch_nps or not img_norm_nps: ## if there are no images/patches we cannot for this sample
        return None
      
    assert all(s == patch_dims[0] for s in patch_dims), "Not all patches have the same shape"
    ph, pw, img_channels = img_nps[0].shape ## just taking from last one      

    patch_strides = find_img_strides(img_width = W_final,
                                    patch_height = patch_dims[0][0],
                                    min_prop_overlap = None,
                                    n_patches = len(patch_nps))
                                    
    ## zero map to add all together
    if  ext_interest == "_inst.npy":
        next_id = int(1) ## for count for "_inst.npy"
        reconfig_probs_map = np.zeros((patch_dims[0][0], W_final), dtype=np.int32)
    else:
        reconfig_probs_map = np.zeros((patch_dims[0][0], W_final), dtype=np.float32)
    reconfig_img_map = np.zeros((patch_dims[0][0], W_final, img_channels))
    reconfig_count_map = np.zeros((patch_dims[0][0], W_final))
    reconfig_cht_seg_map = np.zeros((patch_dims[0][0], W_final))
    ndim_norm = img_norm_nps[0].ndim
    H0 = patch_dims[0][0]
    if ndim_norm == 3:
        Cn = img_norm_nps[0].shape[2]
        reconfig_img_norm_map = np.zeros((H0, W_final, Cn), dtype=img_norm_nps[0].dtype)
    elif ndim_norm == 2:
        reconfig_img_norm_map = np.zeros((H0, W_final), dtype=img_norm_nps[0].dtype)
    else:
        print(f"img_norm must be 2D or 3D, got ndim={ndim_norm}, shape={img_norm_nps[0].shape}")
        
    if validation:
        reconfig_hspcs_mask_map = np.zeros((patch_dims[0][0], W_final), dtype=np.uint16)

    if validation:
        iterator = zip(patch_strides, patch_paths, patch_nps, cht_seg_nps, img_nps, img_norm_nps, hspcs_mask_nps)
    else:
        iterator = zip(patch_strides, patch_paths, patch_nps, cht_seg_nps, img_nps, img_norm_nps)

    for items in iterator:
        if validation:
            stride, path, probs, cht, img, img_norm, hspcs = items
        else:
            stride, path, probs, cht, img, img_norm = items

        start_x, end_x = stride
        sl_x   = slice(start_x, end_x)
        diff_x = end_x - start_x
        
        if validation:
            patch_hspcs = np.asarray(hspcs)
            if patch_hspcs.ndim == 3:
                if patch_hspcs.shape[0] == 1:
                    patch_hspcs = patch_hspcs[0]
                elif patch_hspcs.shape[-1] == 1:
                    patch_hspcs = patch_hspcs[..., 0]
            target_region = reconfig_hspcs_mask_map[:, sl_x]
            mask_to_paste = (patch_hspcs[:, :diff_x] > 0) & (target_region == 0)
            target_region[mask_to_paste] = patch_hspcs[mask_to_paste]
            reconfig_hspcs_mask_map[:, sl_x] = target_region
        
        if ext_interest == "_probs.npy":
            tile_probs = np.asarray(probs).squeeze().astype(np.float32, copy=False)
            tile_probs = tile_probs[:, :diff_x]
            reconfig_probs_map[:, sl_x] += tile_probs
        elif ext_interest == "_inst.npy": ## instance segmentation -- left-to-right
            inst = np.asarray(probs)
            if inst.ndim == 3:
                inst = inst.squeeze()
            inst = inst.astype(np.int32, copy=False)
            inst = inst[:, :diff_x]
        
            n_uniq = np.unique(inst)
            n_uniq = n_uniq[n_uniq != 0]
            if n_uniq.size:
                remap = {loc_id: gid for gid, loc_id in enumerate(n_uniq, start=next_id)}
                next_id += len(n_uniq)
                ## iterating through slice-spec and global instance labels
                
                area_int = reconfig_probs_map[:, sl_x]  # view
                for loc_id, gid in remap.items():
                    m = (inst == loc_id)
                    write = (area_int == 0) & m
                    if write.any():
                        area_int[write] = gid
                reconfig_probs_map[:, sl_x] = area_int
        
        # always accumulate these; average/binarize later
        reconfig_img_map[:, sl_x, :] += np.asarray(img).astype(np.float32, copy=False)
        if img_norm.ndim == 3:
            reconfig_img_norm_map[:, sl_x, :] += img_norm[:, :diff_x, :]
        elif img_norm.ndim == 2:
            reconfig_img_norm_map[:, sl_x] += img_norm[:, :diff_x]
        else:
            print(f"img_norm must be 2D or 3D, got {img_norm.ndim=} {img_norm.shape=}")

        reconfig_cht_seg_map[:, sl_x] += np.asarray(cht)[:, :diff_x].astype(np.float32, copy=False)
        reconfig_count_map[:, sl_x]   += 1.0

    reconfig_count_map[reconfig_count_map == 0] = 1.0
    if ext_interest == "_probs.npy":
        reconfig_probs_map /= reconfig_count_map
    
    reconfig_img_map  /= reconfig_count_map[:, :, np.newaxis]
    reconfig_cht_seg_map = (reconfig_cht_seg_map / reconfig_count_map >= 0.5).astype(np.uint8)
    denom2d = np.maximum(reconfig_count_map, 1.0) 
    if reconfig_img_norm_map.ndim == 3:
        reconfig_img_norm_map /= denom2d[:, :, None]
    elif reconfig_img_norm_map.ndim == 2:
        reconfig_img_norm_map /= denom2d
    else:
        print(f"reconfig_img_norm_map must be 2D or 3D, got {reconfig_img_norm_map.ndim=} {reconfig_img_norm_map.shape=}")

    ## saving images
    img_uint8 = (np.clip(reconfig_img_map, 0, 255)).astype(np.uint8).squeeze() # clamp and convert
    Image.fromarray(img_uint8).save(os.path.join(target_dir, f"{large_img_rootname}.png"))
    ## saving nps
    np.save(os.path.join(target_dir, f"{large_img_rootname}{ext_interest}"), reconfig_probs_map)
    # Save mask as PNG (assumes 2D or 3-channel)
    mask_uint8 = (reconfig_cht_seg_map * 255).astype(np.uint8)
    Image.fromarray(mask_uint8).save(os.path.join(target_dir, f"{large_img_rootname}_mask.png"))

    if validation:
        np.save(os.path.join(target_dir, f"{large_img_rootname}_seg.npy"), reconfig_hspcs_mask_map)
        print(f"{large_img_rootname}: unique cell integers {np.unique(reconfig_hspcs_mask_map)}")
            
    if validation:
        return (reconfig_probs_map, 
                reconfig_img_norm_map, 
                reconfig_hspcs_mask_map, 
                os.path.join(target_dir, f"{large_img_rootname}.png"), 
                reconfig_cht_seg_map)
    else:
        return (reconfig_probs_map, 
                reconfig_img_norm_map, 
                os.path.join(target_dir, f"{large_img_rootname}.png"),
                reconfig_cht_seg_map)

def assemble_probs_per_dir(image_dir: str, 
                           patch_dir : str,
                           cht_final_dim: Union[int, Tuple[int, int]],
                           target_dir: Optional[str] = None, 
                           validation: bool = True,
                           cellprob_thresholds: list = [0.5],
                           med_cell_area: float = 10,
                           ninety_five_perc_area: float = 15,
                           thresholds: list = np.arange(0.2, 0.95, 0.05, dtype=float).tolist(), 
                           metric_save_name = None,
                           target_sub_dir = None,
                           ext_interest: str = "_probs.npy",
                           aug_type: str = "original",
                           rgb_to_grey: str = "rgb",
                           cutoff: Optional[int] = None):
    '''
    args:
    image_dir (str) : path to a directory with all full-size images ((should be rotated and cropped))
    patch_dir (str): path to a directory with all crops, including _probs.npy for each image
    ext_interest (str): default "_probs.npy" -- the segmentation that we are mapping together 
                                "_inst.npy" for froundational models that have own instance seg methods
    returns:
    ap_metrics_df (str): metrics for full-size images at image_dir/stitched dir
    '''
    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
    
    image_dir = str(image_dir)
    patch_dir = str(patch_dir)
    if cutoff is not None:
        assert isinstance(cht_final_dim, tuple)

    if not os.path.isdir(image_dir):
        os.path.expanduser(image_dir)
    if not os.path.isdir(patch_dir):
        os.path.expanduser(patch_dir)
        
    if target_dir is None:
        target_dir = image_dir.replace(os.path.basename(image_dir), "stitched")
        if target_sub_dir is not None:
            target_dir = os.path.join(target_dir, target_sub_dir)

    if not os.path.isdir(target_dir):
        os.makedirs(target_dir, exist_ok = True)

    root_samples_name = os.path.basename(os.path.dirname(image_dir))
    if image_dir.endswith("validation") or image_dir.endswith("crop_and_rotated"):
        if metric_save_name is None:
            metric_save_name = (f"{root_samples_name}_cellcounts_{date_mm_dd_yyyy}.csv")
        else:
            metric_save_name = (f"{metric_save_name}_cellcounts_{date_mm_dd_yyyy}.csv")
        metric_output_csv = os.path.join(os.path.dirname(image_dir), metric_save_name)
    else:
        if metric_save_name is None:
            metric_save_name = (f"{root_samples_name}_cellcounts_{date_mm_dd_yyyy}.csv")
        metric_output_csv = os.path.join(image_dir,metric_save_name)
          
    ## get images
    EXCLUDE_SUFFIXES = ("_mask.png", "_cellseg.png", "_croprot.png", "_full.png")
    
    images = [
        p.name
        for p in Path(image_dir).iterdir()
        if p.is_file()
        and p.suffix.lower() == ".png"
        and not any(p.name.endswith(s) for s in EXCLUDE_SUFFIXES)
    ]    
    all_probs = []
    all_imgs = []
    all_hspcs = []
    all_img_paths = []
    all_cht_masks = []
    for img in images:
        output = assemble_prob_maps(large_img_filepath = img, 
                                       large_img_dir = image_dir,
                                       patch_dir = patch_dir,
                                       target_dir = target_dir,
                                       cht_final_dim = cht_final_dim,
                                       validation = validation,
                                       ext_interest = ext_interest,
                                       rgb_to_grey = rgb_to_grey,
                                       aug_type = aug_type,
                                       cutoff = cutoff)
        if output is None:
            print(f"No patches for {img}")
        elif len(output) == 5:
            prob_np, img_np, hspcs_np, img_path, cht_mask_np = output
            all_hspcs.append(hspcs_np)
            all_cht_masks.append(cht_mask_np)
            all_probs.append(prob_np)
            all_imgs.append(img_np)
            all_img_paths.append(img_path)
        elif len(output) == 4:
            prob_np, img_np, img_path, cht_mask_np = output
            all_cht_masks.append(cht_mask_np)
            all_probs.append(prob_np)
            all_imgs.append(img_np)
            all_img_paths.append(img_path)
        else:
          raise ValueError("Should be 4 or 5 value output from assemble_prob_maps\n as no cell ground truths for inference")
    
    if not validation:
        all_hspcs = None
        thresholds = [0.25, 0.50, 0.75]
    
    print(f"Cell segmentation image found at {target_dir}")
    ap_metrics_df, _,_ = utils.compare_instance_seg(y_pred=all_probs, 
                                                    img=all_imgs, 
                                                    mask=all_hspcs, 
                                                    image_path=all_img_paths, 
                                                    cht_binary=all_cht_masks, 
                                                    thresholds = thresholds, 
                                                    epoch=0,
                                                    train_test = "train",
                                                    cellprob_thresholds = cellprob_thresholds, 
                                                    med_cell_area=med_cell_area, 
                                                    ninety_five_perc_area=ninety_five_perc_area,
                                                    save_prob_maps = False,
                                                    save_fps_dir = target_dir)
    if validation:
        term = "Validation Full-Image Metrics"
    else:
        term = "Full-Image Counts"
        
    print(f"Saving {term} to:", metric_output_csv)
    print(f"{term} DataFrame shape:", ap_metrics_df.shape)
    ap_metrics_df.to_csv(metric_output_csv, index=False)

    return metric_output_csv 
