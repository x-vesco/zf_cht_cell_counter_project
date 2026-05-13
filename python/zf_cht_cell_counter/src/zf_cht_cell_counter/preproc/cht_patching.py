import os
import math
from typing import Optional
import numpy as np
import pandas as pd
from PIL import Image

from skimage.io import imread
from skimage.measure import label, regionprops
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import area_closing, remove_small_objects
from skimage.transform import rotate

## gpu alternatives from cucim
try:
    import cupy as cp
    from cucim.skimage.measure import label as cu_label
    from cucim.skimage.filters import gaussian as cu_gaussian, threshold_otsu as cu_threshold_otsu
    from cucim.skimage.morphology import area_closing as cu_area_closing, remove_small_objects as cu_remove_small_objects
    from cucim.skimage.transform import rotate as cu_rotate
    HAS_GPU_STACK = True
except Exception:
    cp = None
    cu_label = None
    cu_gaussian = None
    cu_threshold_otsu = None
    cu_area_closing = None
    cu_remove_small_objects = None
    cu_rotate = None
    HAS_GPU_STACK = False
    
from torchvision.io import decode_image, ImageReadMode

from zf_cht_cell_counter.utils.image_io import (
    proccess_global_norm_patches, 
    to_uint8_for_pil,
    _load_seg_mask
)

from zf_cht_cell_counter.training.weight_adj_area import (
    compute_pos_weight,
    calc_average_cell_diameter,
    make_and_save_weights,
)

from zf_cht_cell_counter.utils.viz import (
    plot_patch_boxes,
    get_patch_colors,
    export_patch_svgs, 
    export_unrotated_bbox_svg,
    save_raw_gt_panel_png,
    save_gt_png,
    save_rgb_png
)
from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name
from zf_cht_cell_counter.utils.nd2 import nd2_chan_to_idx, max_project_channel

## plotting hyperperams 
PATCH_CMAP = "tab20"
EXCLUDED_COLS = ["#B8860B", "#E41A1C"]
IMG_ALPHA = 0.8
BDR_ALPHA = 0.6
BDR_FRAC = 1/16

def _to_cpu(arr):
    if HAS_GPU_STACK and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return arr


def _should_use_gpu_for_full_image(
    *,
    gpu_enabled,
    height: int,
    width: int,
    expensive_ops: bool = True,
) -> bool:
    """
    guardrail
      - GPU for large full images + expensive chained ops, CPU for small images
    """
    if not HAS_GPU_STACK:
        return False
    if isinstance(gpu_enabled, str):
        if gpu_enabled.lower() == "auto":
            px = int(height) * int(width)
            return expensive_ops and px >= (1024 * 1024)
        return gpu_enabled.lower() in {"1", "true", "yes", "y", "gpu"}
    return bool(gpu_enabled)
  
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
                 rgb_to_grey: Optional[str] = None,
                 patch_label_viz_dir: Optional[str] = None,
                 label_color_viz_dir: Optional[str] = None,
                 label_bw_viz_dir: Optional[str] = None,
                 rgb_border_viz_dir: Optional[str] = None,
                 excluded_patch_hex_colors = EXCLUDED_COLS,
                 cmap_name: str = PATCH_CMAP,
                 write_patch_files: bool = True,
                 output_mode: str = "png",
                 nd2_rgb_index: Optional[str] = None,
                 cht_nd2_chan: Optional[str] = None,
                 hspc_nd2_chan: Optional[str] = None,                 
                 ):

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
    
    patch_colors = get_patch_colors(
        len(stride_pairs),
        cmap_name=cmap_name,
        excluded_hex=excluded_patch_hex_colors,
    )
    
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
            if write_patch_files:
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
        
        if write_patch_files:
            if output_mode == "png":
                new_mask_path = os.path.join(patch_dir,f"{root_name}{patch_suffix}_mask.png")
                new_image_path = os.path.join(patch_dir,f"{root_name}{patch_suffix}.png")
                patch_img_uint8 = to_uint8_for_pil(patch_img)                 
                patch_mask_uint8 = to_uint8_for_pil(patch_mask) 
                patch_img_png = Image.fromarray(patch_img_uint8)
                patch_mask_png = Image.fromarray(patch_mask_uint8, mode="L")
                patch_img_png.save(new_image_path)
                patch_mask_png.save(new_mask_path)
            elif output_mode == "npy":
                np.save(os.path.join(patch_dir, f"{root_name}{patch_suffix}.npy"), patch_img)
                np.save(os.path.join(patch_dir, f"{root_name}{patch_suffix}_mask.npy"), patch_mask)
            else:
                raise ValueError(f"Unsupported output_mode={output_mode}. Use 'png' or 'npy'.")
              
        if patch_label_viz_dir is not None:
            viz_panel_path = os.path.join(patch_label_viz_dir,f"{root_name}{patch_suffix}.png")
            patch_img_uint8 = to_uint8_for_pil(patch_img)            
            save_raw_gt_panel_png(raw_patch=patch_img_uint8, 
                                  gt_labels=patch_seg_npy,     
                                  save_path=viz_panel_path,
                                  gap_px=2,
                                  seed=42, 
                                  border_color=patch_colors[idx],
                                  border_frac=BDR_FRAC,
                                  )

        if label_color_viz_dir is not None:
            viz_col_label_path = os.path.join(label_color_viz_dir,f"{root_name}{patch_suffix}.png")
            save_gt_png(gt_labels=patch_seg_npy,     
                        save_path=viz_col_label_path,
                        instance_color=True,
                        seed=42, 
                        border_color=patch_colors[idx],
                        border_frac=BDR_FRAC,
                        border_alpha=BDR_ALPHA,
                        )
        if label_bw_viz_dir is not None:
            viz_bw_label_path = os.path.join(label_bw_viz_dir,f"{root_name}{patch_suffix}.png")
            save_gt_png(gt_labels=patch_seg_npy,     
                        save_path=viz_bw_label_path,
                        instance_color=False,
                        seed=42,
                        border_color=patch_colors[idx],
                        border_frac=BDR_FRAC,
                        border_alpha=BDR_ALPHA,
                        )
                            
        if rgb_border_viz_dir is not None:
            viz_rgb_border_path = os.path.join(rgb_border_viz_dir, f"{root_name}{patch_suffix}.png")
            patch_img_uint8 = to_uint8_for_pil(patch_img)             
            save_rgb_png(rgb_img=patch_img_uint8,
                        save_path=viz_rgb_border_path,
                        border_color=patch_colors[idx],
                        border_frac=BDR_FRAC,
                        border_alpha = IMG_ALPHA,
                        )
            
def dir_image_proc_cht(root_dir, 
                      cht_train_dir, 
                      aug_type: Optional[str] = None,
                      rgb_to_grey: Optional[str] = None,
                      patch_dir = None, 
                      patch_height = None, 
                      cht_final_dim = None, 
                      print_img = True, 
                      create_weight_maps = True,
                      rotation_marigin = None,
                      crop_rot_bbox_svg_dir: Optional[str] = None,
                      cht_bbox_svg_dir: Optional[str] = None,
                      patch_bbox_svg_dir: Optional[str] = None, 
                      patch_label_viz_dir: Optional[str] = None, 
                      label_color_viz_dir: Optional[str] = None,
                      label_bw_viz_dir: Optional[str] = None,
                      rgb_border_viz_dir: Optional[str] = None,
                      excluded_patch_hex_colors = EXCLUDED_COLS,
                      cmap_name: str = PATCH_CMAP, 
                      gpu_enabled = "auto",
                      write_patch_files: bool = True,
                      output_mode: str = "png",
                      write_crop_and_rotated: bool = True,                      
                      nd2_rgb_index: Optional[str] = None,
                      cht_nd2_chan: Optional[str] = None,
                      hspc_nd2_chan: Optional[str] = None,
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
  def find_create_dir(dir: Optional[str] = None):
    if dir is None:
        return None
    if not os.path.exists(dir):
      dir = os.path.expanduser(dir)
    ## create directory if does not exist
    if not os.path.exists(dir):
      os.makedirs(dir)
    return dir
  
  cht_train_dir= find_create_dir(cht_train_dir)
  patch_dir = find_create_dir(patch_dir) 
  crop_rot_bbox_svg_dir = find_create_dir(crop_rot_bbox_svg_dir)
  cht_bbox_svg_dir = find_create_dir(cht_bbox_svg_dir)
  patch_bbox_svg_dir = find_create_dir(patch_bbox_svg_dir)
  patch_label_viz_dir = find_create_dir(patch_label_viz_dir)
  label_color_viz_dir = find_create_dir(label_color_viz_dir)
  label_bw_viz_dir = find_create_dir(label_bw_viz_dir)
  rgb_border_viz_dir = find_create_dir(rgb_border_viz_dir)
  
  if not os.path.exists(root_dir):
      root_dir = os.path.expanduser(root_dir)
      
  all_files = os.listdir(root_dir)
  use_nd2 = nd2_rgb_index is not None and hspc_nd2_chan is not None
  if use_nd2:
      output_mode = "npy"
      
  root_names = list(set(
      f.split("_mask.png")[0] if f.endswith("_mask.png")
      else f.split(".json")[0] if f.endswith(".json")
      else f.split(".tif")[0] if f.endswith(".tif")
      else f.split(".nd2")[0] if f.endswith(".nd2")
      else None
      for f in all_files
      if (
          f.endswith("_mask.png")
          or f.endswith(".json")
          or f.endswith(".tif")
          or f.endswith(".nd2")
      )
      and not is_blocked_model_input_name(f)
  ))

  # directory to store info from regions calculation
  cht_info = {}

  for root_name in root_names:
      img_path  = os.path.join(root_dir, f"{root_name}.png")
      nd2_path = os.path.join(root_dir, f"{root_name}.nd2")      
      cht_mask_path = os.path.join(root_dir, f"{root_name}_mask.png")
      seg_cell_path = os.path.join(root_dir, f"{root_name}_seg.npy")

      if (os.path.exists(img_path) or os.path.exists(nd2_path)) and os.path.exists(cht_mask_path): 
      
          if os.path.exists(seg_cell_path):
              cell_seg = _load_seg_mask(seg_cell_path)
          # label connected components in the binary image
          mask_image = imread(cht_mask_path, as_gray=True)
          use_gpu_full = _should_use_gpu_for_full_image(
              gpu_enabled=gpu_enabled,
              height=int(mask_image.shape[0]),
              width=int(mask_image.shape[1]),
              expensive_ops=True,
          )
          if use_gpu_full:
              labels = cu_label(cp.asarray(mask_image))
              labels = cp.asnumpy(labels)
          else:
              labels = label(mask_image)
              
          # compute region properties for each object using regionprops
          regions = regionprops(labels)

          if regions:
            if use_nd2 and os.path.exists(nd2_path):
                hspc_idx = nd2_chan_to_idx(
                    nd2_chan=hspc_nd2_chan,
                    nd2_rgb_index=nd2_rgb_index,
                )
                cht_idx = (
                    nd2_chan_to_idx(
                        nd2_chan=cht_nd2_chan,
                        nd2_rgb_index=nd2_rgb_index,
                    )
                    if cht_nd2_chan is not None
                    else hspc_idx
                )
                img_np = max_project_channel(
                    nd2_path=nd2_path,
                    channel_idx=hspc_idx,
                    normalize=True,
                    as_uint8=False,
                )
                img_np_grey = max_project_channel(
                    nd2_path=nd2_path,
                    channel_idx=cht_idx,
                    normalize=True,
                    as_uint8=True,
                )              
            else:
                img_t = decode_image(img_path, mode=ImageReadMode.RGB)
                img_np = img_t.cpu().detach().permute(1, 2, 0).numpy()
                img_np_grey = (0.299*img_np[...,0] + 0.587*img_np[...,1] + 0.114*img_np[...,2]).astype(np.uint8)

            ## smoothing out image 
            if use_gpu_full:
                img_np_grey_gpu = cp.asarray(img_np_grey)
                z = cu_gaussian(img_np_grey_gpu, sigma=2)
                x = cu_threshold_otsu(z)
                bw = z > x
                bw = cu_area_closing(bw, area_threshold=100)
                bw = cu_remove_small_objects(bw, min_size=20)
                labels_fish = cp.asnumpy(cu_label(bw))
            else:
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
                    if use_gpu_full:
                        img_np_rot = _to_cpu(cu_rotate(cp.asarray(img_np), rot_angle, center=(x_mask, y_mask), resize=False))
                        mask_image_rot = _to_cpu(cu_rotate(cp.asarray(mask_image), rot_angle, center=(x_mask, y_mask), resize=False, order=0, preserve_range=True)).astype(mask_image.dtype)
                    else:
                        img_np_rot = rotate(img_np, rot_angle, center = (x_mask, y_mask), resize=False)
                        mask_image_rot = rotate(mask_image, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(mask_image.dtype)                  
                    ## make sure still have same integers as before for labelling
                    assert np.array_equal(np.sort(np.unique(mask_image)), np.sort(np.unique(mask_image_rot))), f"{img_path}\nMask Values are not equal\nBefore rotation: {np.unique(mask_image)}\nAfter rotation: {np.unique(mask_image_rot)}"
                    if os.path.exists(seg_cell_path):
                        if use_gpu_full:
                            cell_seg_rot = _to_cpu(cu_rotate(cp.asarray(cell_seg), rot_angle, center=(x_mask, y_mask), resize=False, order=0, preserve_range=True)).astype(cell_seg.dtype)
                        else:
                            cell_seg_rot = rotate(cell_seg, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(cell_seg.dtype)
                        orig_vals = set(np.unique(cell_seg))
                        rot_vals  = set(np.unique(cell_seg_rot))
                        diff = orig_vals.symmetric_difference(rot_vals)
                        assert ((len(diff) / len(orig_vals)) < 0.10) or (len(diff) < 10), f"At rotation: {rot_angle}, {img_path}\n Cell integers: {diff} are not found in rotated image"
                    else:
                        cell_seg_rot = None
            else:
                if use_gpu_full:
                    img_np_rot = _to_cpu(cu_rotate(cp.asarray(img_np), rot_angle, center=(x_mask, y_mask), resize=False))
                    mask_image_rot = _to_cpu(cu_rotate(cp.asarray(mask_image), rot_angle, center=(x_mask, y_mask), resize=False, order=0, preserve_range=True)).astype(mask_image.dtype)
                else:
                    img_np_rot = rotate(img_np, rot_angle, center = (x_mask, y_mask), resize=False)
                    mask_image_rot = rotate(mask_image, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(mask_image.dtype)
                ## make sure still have same integers as before for labelling
                assert np.array_equal(np.sort(np.unique(mask_image)), np.sort(np.unique(mask_image_rot))), f"{img_path}\nMask Values are not equal\nBefore rotation: {np.unique(mask_image)}\nAfter rotation: {np.unique(mask_image_rot)}"
                if os.path.exists(seg_cell_path):
                    if use_gpu_full:
                        cell_seg_rot = _to_cpu(cu_rotate(cp.asarray(cell_seg), rot_angle, center=(x_mask, y_mask), resize=False, order=0, preserve_range=True)).astype(cell_seg.dtype)
                    else:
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
                "full_height": int(img_np.shape[0]),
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
                      rgb_to_grey = rgb_to_grey,
                      patch_label_viz_dir=patch_label_viz_dir,
                      label_color_viz_dir=label_color_viz_dir,
                      label_bw_viz_dir=label_bw_viz_dir,
                      rgb_border_viz_dir=rgb_border_viz_dir,
                      write_patch_files=write_patch_files,
                      output_mode=output_mode,                      
                      )
  
      ## getting height and width for rotated image
      height_img, width_img = img_np_rot.shape[:2]
  
      ## bounding box dimensions dealing with sizing issues
      bb_minr = center_r - half_cht_dim
      bb_maxr = center_r + half_cht_dim
      ## now for columns
      bb_minc = center_c - half_cht_dim
      bb_maxc = center_c + half_cht_dim

      ## for visualization
      half_patch_h = patch_height // 2
      patchcrop_minr = center_r - half_patch_h
      patchcrop_maxr = center_r + half_patch_h
      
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

      if write_crop_and_rotated:  
          ## saving mask, image, and seg_npy to new, specified directory
          crop_and_pad_mask_uint8 = to_uint8_for_pil(crop_and_pad_mask) 
          new_mask_png = Image.fromarray(crop_and_pad_mask_uint8, mode="L")
          new_mask_png.save(new_image_path.replace(".png", "_mask.png"))
          if use_nd2:
              crop_np = np.asarray(crop_and_pad_img, dtype=np.float32)
              crop_np = np.clip(crop_np, 0.0, 1.0)
              np.save(os.path.join(cht_train_dir, root_name + ".npy"), crop_np, allow_pickle=False)
          else:
              crop_and_pad_img_uint8 = to_uint8_for_pil(crop_and_pad_img)
              new_image_png = Image.fromarray(crop_and_pad_img_uint8)
              new_image_png.save(new_image_path)

      export_unrotated_bbox_svg(
          bbox_svg_dir=crop_rot_bbox_svg_dir,
          root_name=root_name,
          bb_minr=bb_minr, bb_minc=bb_minc, bb_maxr=bb_maxr, bb_maxc=bb_maxc,
          flip_lr=flip_lr,
          width_img=width_img,
          root_name_spec=root_name_spec,
          rot_angle_true=rot_angle_true,
          svg_suffix = "cr"
      )

      export_unrotated_bbox_svg(
          bbox_svg_dir=cht_bbox_svg_dir,
          root_name=root_name,
          bb_minr=patchcrop_minr, bb_minc=bb_minc, 
          bb_maxr=patchcrop_maxr, bb_maxc=bb_maxc,
          flip_lr=flip_lr,
          width_img=width_img,
          root_name_spec=root_name_spec,
          rot_angle_true=rot_angle_true,
          svg_suffix = "cht"
      )

      export_patch_svgs(
          stride_pairs=stride_pairs,
          patch_height=int(patch_height),
          cht_final_dim=int(cht_final_dim),
          center_r=int(center_r),
          center_c=int(center_c),
          height_img=int(height_img),
          width_img=int(width_img),
          flip_lr=bool(flip_lr),
          rot_angle_true=float(rot_angle_true),
          root_name_spec=root_name_spec,
          root_name=root_name,
          patch_bbox_svg_dir=patch_bbox_svg_dir, 
          excluded_hex=excluded_patch_hex_colors,
          cmap_name=cmap_name,
          )

      if print_img:
          from pathlib import Path
          import matplotlib.pyplot as plt
  
          fig, ax = plt.subplots()
      
          ax.imshow(crop_and_pad_img)
          plot_patch_boxes(
              ax,
              stride_pairs,
              patch_height,
              cht_final_dim,
              excluded_hex=excluded_patch_hex_colors,
          )
          ax.axis("off")
      
          p = Path(new_image_path)
          save_path = str(p.with_name(f"{p.stem}_croprot.png"))
          fig.savefig(save_path, dpi=300, bbox_inches="tight")
          plt.close(fig)
    
          # Save figure
          save_path = new_image_path.replace(".png", "_croprot.png")
          fig.savefig(save_path, dpi=600, bbox_inches="tight")
          plt.close(fig)

          ##OLD VISUALIZATION TO ASSURE WORKING CORRECTLY 
          # fig, axes = plt.subplots(1, 3, figsize=(20, 5), constrained_layout=True)
          # reloading original image
          #img = Image.open(img_path)
          # axes[0].imshow(img_np)
          # axes[0].set_title("Original Image")
          # axes[0].axis('off')
          # 
          # # 2) Fish & CHT centroids
          # axes[1].imshow(bw, cmap="gray")
          # axes[1].plot(x_fish, y_fish, 'r+', ms=12, mew=2, label='Fish centroid')
          # axes[1].plot(x_mask, y_mask, 'bo', ms=8, mew=2, label='CHT centroid')
          # axes[1].legend(loc='lower right')
          # axes[1].set_title("Centroids on Body Mask")
          # axes[1].axis('off')

  if "roi_meta_rows" in locals() and roi_meta_rows:
      roi_meta_df = pd.DataFrame(roi_meta_rows)

  print("All patches and image patches have been produced")
  
  if create_weight_maps and patch_dir is not None:
    
      chosen_weight = compute_pos_weight(dir = patch_dir, 
                                         mask_type = "hspc", 
                                         mask_suffix = "_seg.npy", 
                                         )
      avg_diam, ratio = calc_average_cell_diameter(patch_dir,
                                                         cell_ext = "_seg.npy") 
      make_and_save_weights(patch_dir,  
                            sigma=avg_diam, 
                            maximum=chosen_weight.detach().cpu().numpy(), 
                            print_img=False, 
                            cell_ext = "_seg.npy", 
                            new_ext = "_weight.npy")
      print(f"Weights have been produced with a maximum of {chosen_weight} and average cell diameter of {avg_diam}")
      
  ## needed if looking to have model with same patch size     
  return patch_height, cht_final_dim, roi_meta_df

