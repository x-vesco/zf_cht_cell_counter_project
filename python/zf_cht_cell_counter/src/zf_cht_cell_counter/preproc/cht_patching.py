import json
import math
from typing import Optional, Any
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor

from skimage.measure import label, regionprops
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import (
    area_closing,
    remove_small_objects,
    binary_closing,
    binary_dilation,
    disk,
)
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

from zf_cht_cell_counter.utils.image_io import (
    proccess_global_norm_patches, 
    to_uint8_for_pil,
    _load_seg_mask,
    load_binary_cht,
    load_image_dynamic,
)

from zf_cht_cell_counter.training.weight_adj_area import (
    compute_pos_weight,
    calc_average_cell_diameter,
    make_and_save_weights_cv2_additive,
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
from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name, _collect_model_input_paths
from zf_cht_cell_counter.utils.nd2_io import load_nd2_mip

## plotting hyperperams 
PATCH_CMAP = "tab20"
EXCLUDED_COLS = ["#B8860B", "#E41A1C"]
IMG_ALPHA = 0.8
BDR_ALPHA = 0.6
BDR_FRAC = 1/16


def _resolve_worker_count(worker_count, *, gpu_enabled, n_items: int) -> int:
    """Choose a safe worker count for per-image CHT preprocessing.

    GPU-backed rotations and morphology are already parallel on-device and can
    lose performance or exhaust VRAM when several Python workers feed one GPU,
    so explicit GPU mode defaults to one worker.  CPU mode can benefit from a
    small thread pool because the workload mixes image I/O with NumPy/scikit-image
    kernels that commonly release the GIL.
    """
    if n_items <= 1:
        return 1
    if worker_count is None:
        return 1
    if isinstance(worker_count, str):
        mode = worker_count.strip().lower()
        if mode in {"", "1", "none", "off", "false", "no"}:
            return 1
        if mode == "auto":
            if gpu_enabled is True or (isinstance(gpu_enabled, str) and gpu_enabled.lower() == "gpu"):
                return 1
            cpu_count = os.cpu_count() or 1
            return max(1, min(n_items, cpu_count, 4))
        worker_count = int(mode)
    return max(1, min(int(worker_count), n_items))
  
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

def robust_center_from_mask(mask_image, min_fg_fraction: float = 0.10):
    """
    Compute a robust center for a binary mask by removing tiny components, then
    taking the center of the bounding box over remaining foreground. This
    keeps center selection tied to the spatial extent that contains the largest
    retained foreground mass after filtering.
    """
    bw_orig = np.asarray(mask_image) > 0
    fg_area = int(np.count_nonzero(bw_orig))
    if fg_area == 0:
        raise ValueError("mask_image is empty; no foreground pixels found")

    min_size = max(1, int(np.ceil(float(min_fg_fraction) * fg_area)))
    bw = remove_small_objects(bw_orig, min_size=min_size)
    ys_f, xs_f = np.where(bw)
    if len(xs_f) == 0:
        ys_f, xs_f = np.where(bw_orig)
    minr = int(ys_f.min())
    maxr = int(ys_f.max()) + 1
    minc = int(xs_f.min())
    maxc = int(xs_f.max()) + 1
    return float((minr + maxr) / 2.0), float((minc + maxc) / 2.0)


def max_foreground_box_center(
    mask_image,
    box_height: int,
    box_width: int,
    min_fg_fraction: float = 0.10,
    return_score: bool = False,
):
    """
    Find the center whose fixed-size box captures the maximum foreground pixels
    after small-component filtering.
    """
    bw_orig = np.asarray(mask_image) > 0
    fg_area = int(np.count_nonzero(bw_orig))
    if fg_area == 0:
        raise ValueError("mask_image is empty; no foreground pixels found")

    min_size = max(1, int(np.ceil(float(min_fg_fraction) * fg_area)))
    bw = remove_small_objects(bw_orig, min_size=min_size)
    if int(np.count_nonzero(bw)) == 0:
        bw = bw_orig

    h, w = bw.shape
    bh = int(min(box_height, h))
    bwid = int(min(box_width, w))
    if bh <= 0 or bwid <= 0:
        raise ValueError(f"Invalid box size ({box_height}, {box_width}) for mask shape {bw.shape}")

    ii = np.pad(bw.astype(np.int32), ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    win_scores = (
        ii[bh:, bwid:]
        - ii[:-bh, bwid:]
        - ii[bh:, :-bwid]
        + ii[:-bh, :-bwid]
    )
    best_flat = int(np.argmax(win_scores))
    best_minr, best_minc = np.unravel_index(best_flat, win_scores.shape)
    best_sum = int(win_scores[best_minr, best_minc])
    center_r = int(best_minr) + (bh / 2.0)
    center_c = int(best_minc) + (bwid / 2.0)
    if return_score:
        return float(center_r), float(center_c), int(best_sum)
    return float(center_r), float(center_c)
  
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

    if n_patches <= 1:
        return [(0, patch_height)]
      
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
                      preprocessing_backend: str = "legacy",                      
                      rgb_to_grey: Optional[str] = None,
                      cht_rgb_to_grey: Optional[str] = None,
                      hspc_rgb_to_grey: Optional[str] = None,
                      patch_dir = None, 
                      patch_height = None, 
                      cht_final_dim = None, 
                      geom_config: Optional[str] = None,
                      geom_dataset_name: Optional[str] = None,                      
                      print_img = True, 
                      create_weight_maps = True,
                      rotation_marigin = None,
                      gpu_enabled = "auto",
                      cht_worker_count = 1,                      
                      write_patch_files: bool = True,
                      output_mode: str = "png",
                      cht_min_object_size: Optional[int] = None,
                      cht_close_radius: Optional[int] = None,
                      cht_dilate_radius: Optional[int] = None,                      
                      write_crop_and_rotated: bool = True,                      
                      nd2_rgb_index: Optional[str] = None,
                      cht_nd2_chan: Optional[str] = None,
                      hspc_nd2_chan: Optional[str] = None,
                      crop_rot_bbox_svg_dir: Optional[str] = None,
                      cht_bbox_svg_dir: Optional[str] = None,
                      patch_bbox_svg_dir: Optional[str] = None, 
                      patch_label_viz_dir: Optional[str] = None, 
                      label_color_viz_dir: Optional[str] = None,
                      label_bw_viz_dir: Optional[str] = None,
                      rgb_border_viz_dir: Optional[str] = None,
                      excluded_patch_hex_colors = EXCLUDED_COLS,
                      cmap_name: str = PATCH_CMAP, 
                      ):
  """
  root_dir (str):
  In this directory we need three aspects to each image in the same directory:
    {root_file_name}.png -- RGB "raw" original dimension image
    {root_file_name}_mask/[.png or .npy] -- interpolated predicted CHT mask
    OPTIONAL -- {root_file_name}_seg.npy -- labeled cells 
  
  If write_patch_files is True:  
      This function will output another directory (cht_train_new) with same images but proccessed for CHT segmenation
        {cht_train_dir}/{root_file_name}.png 
        {cht_train_dir}/{root_file_name}_mask.png
        {cht_train_dir}/{root_file_name}_seg.npy
  """

  backend = (preprocessing_backend or "legacy").strip().lower()
  if backend in {"cv2", "cv2_roi", "cv2_roi_local", "roi_local"}:
      from zf_cht_cell_counter.preproc.cht_roi_local import dir_image_proc_cht_roi_local

      roi_gpu_enabled = "cpu" if str(gpu_enabled).strip().lower() == "auto" else gpu_enabled
      patch_height_used, cht_final_dim_used, roi_meta = dir_image_proc_cht_roi_local(
          root_dir=root_dir,
          cht_train_dir=cht_train_dir,
          patch_dir=patch_dir,
          patch_height=patch_height,
          cht_final_dim=cht_final_dim,
          create_weight_maps=create_weight_maps,
          gpu_enabled=roi_gpu_enabled,
          output_mode=output_mode,
          rgb_to_grey=rgb_to_grey,
          cht_rgb_to_grey=cht_rgb_to_grey,
          hspc_rgb_to_grey=hspc_rgb_to_grey,
          nd2_rgb_index=nd2_rgb_index,
          cht_nd2_chan=cht_nd2_chan,
          hspc_nd2_chan=hspc_nd2_chan,
          cht_min_object_size=cht_min_object_size,
          cht_close_radius=cht_close_radius,
          cht_dilate_radius=cht_dilate_radius,
      )
      if isinstance(roi_meta, pd.DataFrame):
          roi_meta_df = roi_meta
      elif isinstance(roi_meta, dict):
          roi_meta_df = pd.DataFrame(roi_meta.get("images", []))
      elif roi_meta is None:
          roi_meta_df = None
      else:
          raise TypeError(
              "cv2_roi_local preprocessing metadata must be a dict, DataFrame, or None; "
              f"got {type(roi_meta)!r}."
          )
      return patch_height_used, cht_final_dim_used, roi_meta_df      
  if backend != "legacy":
      raise ValueError(
          "preprocessing_backend must be 'legacy' or 'cv2_roi_local' "
          f"(accepted aliases: cv2, cv2_roi, roi_local); got {preprocessing_backend!r}."
      )
      
  def _normalize_geom_dim(value, name: str):
      if value is None:
          return None
      if isinstance(value, np.ndarray):
          value = value.tolist()
      if isinstance(value, (list, tuple)):
          if len(value) == 0:
              return None
          if len(value) == 1:
              return int(value[0])
          raise ValueError(
              f"dir_image_proc_cht requires a scalar {name}; got {value!r}. "
              "Select one dataset with geom_dataset_name when using combined geometry."
          )
      if isinstance(value, str):
          sval = value.strip()
          if sval == "":
              return None
          if (sval.startswith("(") and sval.endswith(")")) or (sval.startswith("[") and sval.endswith("]")):
              parts = [part.strip() for part in sval[1:-1].split(",") if part.strip()]
              if len(parts) == 1:
                  return int(float(parts[0]))
              raise ValueError(
                  f"dir_image_proc_cht requires a scalar {name}; got {value!r}. "
                  "Select one dataset with geom_dataset_name when using combined geometry."
              )
          return int(float(sval))
      return int(value)

  def _resolve_geom_value(config: dict, key: str):
      value = config.get(key)
      if isinstance(value, dict):
          if geom_dataset_name is None:
              raise ValueError(
                  f"geom_config field {key!r} is dataset-specific; pass geom_dataset_name. "
                  f"Available datasets: {sorted(value)}"
              )
          if geom_dataset_name not in value:
              raise KeyError(
                  f"geom_dataset_name={geom_dataset_name!r} not found in geom_config field {key!r}. "
                  f"Available datasets: {sorted(value)}"
              )
          value = value[geom_dataset_name]
      return _normalize_geom_dim(value, key)

  if geom_config is not None:
      geom_path = Path(geom_config).expanduser().resolve()
      if not geom_path.is_file():
          raise FileNotFoundError(f"geom_config does not exist: {geom_path}")
      with geom_path.open("r", encoding="utf-8") as fh:
          geom = json.load(fh)
      if patch_height is None:
          patch_height = _resolve_geom_value(geom, "patch_height")
      if cht_final_dim is None:
          cht_final_dim = _resolve_geom_value(geom, "cht_final_dim")
          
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
  
  
  if cht_rgb_to_grey is None:
      cht_rgb_to_grey = rgb_to_grey 
  if hspc_rgb_to_grey is None:
      hspc_rgb_to_grey = rgb_to_grey 
      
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
  
  # directory to store info from regions calculation
  cht_info = {}
  
  img_paths = _collect_model_input_paths(root_dir)
  def _process_one_cht_image(img_path):

      img_base = str(Path(img_path).with_suffix(""))
      seg_cell_path = f"{img_base}_seg.npy"
      root_name = Path(img_path).stem
        
      mask_image, cht_mask_path = load_binary_cht(
          img_base=img_base,
          dtype=np.uint8,
          add_channel_dim=False,
      )
      if mask_image is None:
          print(f"No CHT image found for root: {root_name}")
          return None
        
      cell_seg = None
      if os.path.exists(seg_cell_path):
          cell_seg = _load_seg_mask(seg_cell_path)
    
      use_gpu_full = _should_use_gpu_for_full_image(
          gpu_enabled=gpu_enabled,
          height=int(mask_image.shape[0]),
          width=int(mask_image.shape[1]),
          expensive_ops=True,
      )

      mask_for_regions = mask_image > 0
      # Optional: remove small CHT fragments/noise
      if cht_min_object_size is not None:
          mask_for_regions = remove_small_objects(
              mask_for_regions,
              min_size=int(cht_min_object_size)
          )

      # close small holes
      if cht_close_radius is not None and int(cht_close_radius) > 0:
          mask_for_regions = binary_closing(
              mask_for_regions,
              footprint=disk(int(cht_close_radius))
          )
      # dilate to merge  CHT fragments
      if cht_dilate_radius is not None and int(cht_dilate_radius) > 0:
          mask_for_regions = binary_dilation(
              mask_for_regions,
              footprint=disk(int(cht_dilate_radius))
          )
      if use_gpu_full:
          labels = cu_label(cp.asarray(mask_for_regions))
          labels = cp.asnumpy(labels)
      else:
          labels = label(mask_for_regions)
  
        # compute region properties for each object using regionprops
      regions = regionprops(labels)

      if regions:
        if output_mode == "npy":
            img_np, ext = load_image_dynamic(
                path=img_path,
                nd2_rgb_index=nd2_rgb_index,
                dtype=np.uint8,
                prefer_norm_npy=False,
                nd2_channel=hspc_nd2_chan,
                rgb_to_grey=hspc_rgb_to_grey,
                squeeze=True,
            )            
        else:
            img_np, ext = load_image_dynamic(
                path=img_path,
                nd2_rgb_index=nd2_rgb_index,
                dtype=np.uint8,
                prefer_norm_npy=False,
                nd2_channel="RGB",
                rgb_to_grey="rgb",
                squeeze=True,
            )            

        cht_np, ext = load_image_dynamic(
            path=img_path,
            nd2_rgb_index=nd2_rgb_index,
            dtype=np.uint8,
            prefer_norm_npy=False,
            nd2_channel=cht_nd2_chan,
            rgb_to_grey=cht_rgb_to_grey,
            squeeze=True,
        )            
        ## smoothe out image 
        if use_gpu_full:
            cht_np_gpu = cp.asarray(cht_np)
            z = cu_gaussian(cht_np_gpu, sigma=2)
            x = cu_threshold_otsu(z)
            bw = z > x
            bw = cu_area_closing(bw, area_threshold=100)
            bw = cu_remove_small_objects(bw, min_size=20)
            labels_fish = cp.asnumpy(cu_label(bw))
        else:
            z = gaussian(cht_np, sigma = 2) 
            x = threshold_otsu(z) ## applying thresholding
            bw = z > x ## creating binary mask
            bw = area_closing(bw, area_threshold = 100) ## closing
            bw = remove_small_objects(bw, min_size = 20) ## removing any small images
            labels_fish = label(bw)
            
        ## to calculate centoid to rotate w/ fish comparision
        regions_fish = regionprops(labels_fish)
        h, w = cht_np.shape[:2]
        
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
                if cell_seg is not None:
                    cell_seg_rot = np.fliplr(cell_seg)
                else:
                    cell_seg_rot = None
            elif -rotation_marigin < rot_angle < rotation_marigin or rot_angle > (360-rotation_marigin):
                img_np_rot    = img_np
                mask_image_rot = mask_image
                if cell_seg is not None:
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
                if cell_seg is not None:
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
            if cell_seg is not None:
                if use_gpu_full:
                    cell_seg_rot = _to_cpu(cu_rotate(cp.asarray(cell_seg), rot_angle, center=(x_mask, y_mask), resize=False, order=0, preserve_range=True)).astype(cell_seg.dtype)
                else:
                    cell_seg_rot = rotate(cell_seg, rot_angle, center = (x_mask, y_mask), resize=False, order=0, preserve_range=True).astype(cell_seg.dtype)
                orig_vals = set(np.unique(cell_seg))
                rot_vals  = set(np.unique(cell_seg_rot))
                diff = orig_vals.symmetric_difference(rot_vals)
                if (len(diff) / len(orig_vals)) < 0.05 or (len(diff) < 10):
                    print(f"At rotation: {rot_angle}, {img_path}\n Cell integers: {diff} are not found in rotated image")
            else:
                cell_seg_rot = None

        ys, xs = np.where(mask_image_rot > 0)
        if len(xs) == 0:
            raise ValueError("mask_image_rot is empty; no foreground pixels found")
        minr = int(ys.min())
        maxr = int(ys.max()) + 1
        minc = int(xs.min())
        maxc = int(xs.max()) + 1
        
        center_r_robust, center_c_robust = robust_center_from_mask(
            mask_image_rot,
            min_fg_fraction=0.10,
        )        
        # width is limiting dimension -- height needed for crops 
        height = maxr - minr
        width = maxc - minc        

        info = {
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
            "rot_angle": rot_angle,
            "center_r": int(round(center_r_robust)),
            "center_c": int(round(center_c_robust)),
            }

        return root_name, info

      return None

  resolved_cht_workers = _resolve_worker_count(
      cht_worker_count,
      gpu_enabled=gpu_enabled,
      n_items=len(img_paths),
  )
  if resolved_cht_workers > 1:
      print(f"Processing CHT localization/rotation with {resolved_cht_workers} workers")
      with ThreadPoolExecutor(max_workers=resolved_cht_workers) as executor:
          processed = executor.map(_process_one_cht_image, img_paths)
          for item in processed:
              if item is not None:
                  root_name, info = item
                  cht_info[root_name] = info
  else:
      for img_path in img_paths:
          item = _process_one_cht_image(img_path)
          if item is not None:
              root_name, info = item
              cht_info[root_name] = info
              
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
      print(f"ph {patch_height} cht {cht_final_dim}")
      stride_pairs = find_img_strides(img_width = cht_final_dim, patch_height = patch_height, min_prop_overlap = 0.25)

  roi_meta_rows = []   # list of dicts
  roi_meta_df = None   # make sure always exists
  for img_path in img_paths:

      root_name = Path(img_path).stem
      img_base = str(Path(img_path).with_suffix(""))
      if root_name not in cht_info:
            print("root_name {root_name} not in cht_info")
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

      center_r_opt, center_c_opt = max_foreground_box_center(
          mask_image_rot,
          box_height=patch_height,
          box_width=cht_final_dim,
          min_fg_fraction=0.10,
      )
      center_r = int(round(center_r_opt))
      center_c = int(round(center_c_opt))
      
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

      if write_crop_and_rotated:  
          ## now actually pad
          crop_and_pad_img = np.pad(crop_img, pad_width, mode="constant")
          new_mask_path = os.path.join(cht_train_dir,root_name+'_mask.png')
          new_image_path = os.path.join(cht_train_dir,root_name+'.png')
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
      make_and_save_weights_cv2_additive(patch_dir,  
                            sigma=avg_diam, 
                            maximum=chosen_weight.detach().cpu().numpy(), 
                            print_img=False, 
                            cell_ext = "_seg.npy", 
                            new_ext = "_weight.npy")
      print(f"Weights have been produced with a maximum of {chosen_weight} and average cell diameter of {avg_diam}")
      
  ## needed if looking to have model with same patch size     
  return patch_height, cht_final_dim, roi_meta_df
