import os
import math
from pathlib import Path
from typing import Optional, Union, Sequence

import numpy as np
import torch
from PIL import Image

from statistics import stdev

from skimage.measure import regionprops
from skimage.segmentation import relabel_sequential

def compute_pos_weight(
    dir,
    mask_type="hspc",
    mask_suffix="_seg.npy",
    squareroot=True,
    threshold=124,
):
    """
    Computes a positive class weight for imbalanced segmentation.

    For HSPC:
      - If a corresponding CHT mask exists (*_mask.png), negatives are computed within the CHT region.
      - Otherwise negatives are computed over the whole image/mask array.

    Returns:
      float pos_weight (>= 1.0)
    """
    dir = Path(os.path.expanduser(str(dir)))
    if not dir.exists():
        raise FileNotFoundError(f"Directory not found: {dir}")
    if not dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir}")

    pos_pix_count = 0
    neg_pix_count = 0
    n_masks = 0

    for p in dir.iterdir():
        if not p.name.endswith(mask_suffix):
            continue

        cht_region_path = Path(str(p).replace("_seg.npy", "_mask.png"))

        # --- tail masks stored as images ---
        if mask_type == "tail":
            mask = Image.open(p).convert("L")
            mask_array = np.array(mask)
            mask_np_binary = (mask_array > threshold).astype(np.uint8)

            pos_pixels = int(np.count_nonzero(mask_np_binary))
            neg_pixels = int(mask_np_binary.size - pos_pixels)

        # --- hspc masks stored as npy ---
        elif mask_type == "hspc":
            hspc_np = np.load(p, allow_pickle=True)

            # unwrap { "masks": ... } if present
            if isinstance(hspc_np, np.ndarray) and hspc_np.dtype == object and hspc_np.size == 1:
                hspc_np = hspc_np.item()
            if isinstance(hspc_np, dict):
                hspc_np = hspc_np["masks"]

            hspc_np_binary = (hspc_np > 0).astype(np.uint8)
            pos_pixels = int(np.count_nonzero(hspc_np_binary))

            if cht_region_path.exists():
                cht = Image.open(cht_region_path).convert("L")
                cht_np_binary = (np.array(cht) > 0).astype(np.uint8)
                cht_pos = int(np.count_nonzero(cht_np_binary))

                neg_pixels = max(cht_pos - pos_pixels, 0)
            else:
                neg_pixels = int(hspc_np_binary.size - pos_pixels)

        else:
            raise ValueError(f'mask_type must be "tail" or "hspc", got: {mask_type!r}')

        # skip empty/unreadable cases
        if pos_pixels < 0 or neg_pixels < 0:
            continue

        pos_pix_count += pos_pixels
        neg_pix_count += neg_pixels
        n_masks += 1

    if n_masks == 0:
        print("No masks found — using pos_weight = 1.0")
        return 1.0

    if pos_pix_count < 1 or neg_pix_count < 1:
        print(f"pos pix count: {pos_pix_count} neg pix count: {neg_pix_count} — using pos_weight = 1.0")
        return 1.0

    chosen_weight = neg_pix_count / pos_pix_count

    form_str = "Neg/Pos"
    if squareroot:
        chosen_weight = math.sqrt(max(chosen_weight, 1e-12))
        form_str = f"sqrt({form_str})"

    print(f"Positive Weight Calculated as {form_str} = {chosen_weight} "
          f"(pos={pos_pix_count}, neg={neg_pix_count}, n_masks={n_masks})")
          
    return float(chosen_weight)


def calc_average_cell_diameter(dir, cell_ext = "_seg.npy"):
    '''
    Computes the average diameter of cell for given directory
    args:
      directory (where all training images/masks are)
      mask_type (str): hspc or tail -- semantic segmenation ROI
      sqrt (take square-root of pos_weight) False = neg/(pos*2)
    '''
    # calculating average weight for class imbalence
    if not os.path.exists(dir):
        dir = os.path.expanduser(dir)
    
    all_max_feret_diams = []
    all_min_ax_lens = []
    max_feret_min_ax_ratio = []
    dir_terms = os.listdir(dir)
    threshold = 124 
    for filename in dir_terms:
      if filename.endswith(cell_ext):
          seg_npy_path = os.path.join(dir, filename)
          cell_seg = np.load(seg_npy_path, allow_pickle=True)
          if isinstance(cell_seg, np.ndarray) and cell_seg.dtype == object and cell_seg.size == 1:
              cell_seg = cell_seg.item()
          if isinstance(cell_seg, dict):
              cell_seg = cell_seg["masks"]
          rp_cellseg = regionprops(cell_seg)
          for r in rp_cellseg:
              all_max_feret_diams.append(r.feret_diameter_max) 
              all_min_ax_lens.append(r.minor_axis_length) ## approx lower minimum
              if r.minor_axis_length > 0:
                  max_feret_min_ax_ratio.append(float(r.feret_diameter_max / r.minor_axis_length))
    sd_max_feret = stdev(all_max_feret_diams) if len(all_max_feret_diams) > 1 else 0
    sd_min_ax_len = stdev(all_min_ax_lens) if len(all_min_ax_lens) > 1 else 0
    avg_max_feret = sum(all_max_feret_diams) / len(all_max_feret_diams)  if len(all_max_feret_diams) > 0 else 0
    avg_min_ax_len = sum(all_min_ax_lens) / len(all_min_ax_lens) if len(all_min_ax_lens) > 0 else 0
    print(f"Average cell MAX feret diameter: {avg_max_feret} sd: {sd_max_feret}")
    print(f"Average cell MIN axis length: {avg_min_ax_len} sd: {sd_min_ax_len}")
    
    return float(avg_max_feret), max_feret_min_ax_ratio



def calc_med_cell_p95(
    mask: Union[np.ndarray, torch.Tensor, str, Path, Sequence],
    med_cell_area: Optional[float] = None,
    ninety_five_perc_area: Optional[float] = None,
) -> tuple[Optional[float], Optional[float]]:
    cell_areas = []

    # normalize into an iterable of items
    if isinstance(mask, (np.ndarray, torch.Tensor)):
        mask_iter = mask
    elif isinstance(mask, (str, Path)):
        mask_iter = mask
    elif isinstance(mask, (list, tuple)):
        mask_iter = mask
    else:
        raise TypeError(f"`mask` must be ndarray/tensor/path/list/tuple, got {type(mask)}")

    for sigmask in mask_iter:
        # load/convert to numpy 2D
        if isinstance(sigmask, torch.Tensor):
            mask_np = sigmask.detach().cpu().numpy()
        elif isinstance(sigmask, np.ndarray):
            mask_np = sigmask
        elif isinstance(sigmask, (str, Path)):
            mask_np = np.load(str(sigmask), allow_pickle=True)
        else:
            raise ValueError(f"mask type must be torch, np.ndarray, or a path: {type(sigmask)}")

        ## accounting for squeezeing so no (H,W,1) etc.
        mask_np = np.asarray(mask_np).squeeze()
        if mask_np.ndim != 2:
            continue

        mask_np = mask_np.astype(np.int32, copy=False) 

        # collect component areas
        for r in regionprops(mask_np):
            cell_areas.append(r.area)

    if cell_areas:
        med_cell_area = float(np.median(cell_areas))
        ninety_five_perc_area = float(np.percentile(cell_areas, 95))
    else:
        # if nothing found, keep provided defaults (but ensure they are floats)
        med_cell_area = med_cell_area
        ninety_five_perc_area = ninety_five_perc_area

    return med_cell_area, ninety_five_perc_area


def calc_med_cell_p95_from_loader(loader) -> tuple[float | None, float | None]:
    mcas, p95s = [], []

    for batch in loader:
        img, mask, image_path, padding, wh_og_dim, cht_binary, wgt_map = batch
        mca, p95 = calc_med_cell_p95(mask=mask)

        if isinstance(mca, (float, int)) and np.isfinite(mca):
            mcas.append(float(mca))
        if isinstance(p95, (float, int)) and np.isfinite(p95):
            p95s.append(float(p95))

    if not mcas or not p95s:
        return None, None
        print(f"No found cell areas: Median cell area or 95th perc")

    print(f"cell areas: median {float(np.median(mcas))} 95th percentile:  float(np.median(p95s)")
    return float(np.median(mcas)), float(np.median(p95s))

def resize_patch_height_by_cell(
    train_dir: Union[str, os.PathLike, Path],
    original_ph: int,
    original_cell_area: float,
    min_ph: int = 64,
    max_ph: int | None = None,
    comp_area: int | None = None):
    """
    Scale patch height based on (median) cell area.
    """
    ## calculate cell areas 
    if comp_area is None:
        
        train_dir = Path(train_dir).expanduser()
        seg_files = list(train_dir.rglob("*_seg.npy"))
        
        cell_areas: list[float] = []
        for pth in seg_files:
            if not pth.exists():
                continue
            hspc_np = np.load(pth, allow_pickle=True) ## load in hspcs masks numpy obj
            
            if isinstance(hspc_np, np.ndarray) and hspc_np.dtype == object and hspc_np.size == 1:
                hspc_np = hspc_np.item()
            if isinstance(hspc_np, dict):
                hspc_np = hspc_np["masks"]
            
            if hspc_np is None or np.size(hspc_np) == 0:
                continue ## skip meaningless 
        
            cell_areas.extend(r.area for r in regionprops(hspc_np))
        
        if len(cell_areas) < 1:
            print(f"NO CELL AREAS FOUND:Patches keep original dimension {original_ph}x{original_ph}")
            return original_ph
          
        comp_area = float(np.median(cell_areas))
        p95_area = float(np.percentile(cell_areas, 95))
    else:
        p95_area = comp_area * 1.75 ## for run_unet where they cannot reasonably estimate p95

    ## guarding against non-finite values
    if not np.isfinite(comp_area) or not np.isfinite(original_cell_area) or comp_area <= 0 or original_cell_area <= 0:
        return original_ph

    linear_scale = round(math.sqrt(comp_area / original_cell_area))
    if linear_scale == 1:
        print(f"Patches keep original dimension {original_ph}x{original_ph}")
        return original_ph
    
    new_ph = int(original_ph * linear_scale)
    new_ph = max(min_ph, new_ph)
    if max_ph is not None:
        new_ph = min(max_ph, new_ph)
    
    ## our new patch height that reflects greater size
    print(f"Patches will be {new_ph}x{new_ph}: New cell area {comp_area} pix compared to {original_cell_area} pix")
    return new_ph, comp_area, p95_area

  
### adapted from  https://github.com/robomorelli/cell_counting_yellow/blob/master/utils.py
def make_and_save_weights(dir,  
                          sigma=4.1, 
                          maximum=7, 
                          print_img=False, 
                          cell_ext = "_seg.npy", 
                          new_ext = "_weight.npy"):
    '''
    create weight maps (_weight.npy) for each patch based on sigma(cell size (flt))
    and maximum weight value (flt) 
    args:
    maximum (flt): typically set to positive weight of cells 
    print_img(flt): if TRUE, print heatmaps of weights for patch
    cell_ext (str): the extension of the cell annotation
    new_ext (str): the extension of new weight maps that wil be saved
    '''                        
    import cv2
    from scipy.ndimage import distance_transform_edt, find_objects
    from skimage.morphology import dilation, footprint_rectangle
    
    if not os.path.exists(dir):
      dir = os.path.expanduser(dir)

    all_weights = []
    dir_terms = os.listdir(dir)

    for filename in dir_terms:
          seg_npy_path = os.path.join(dir, filename)
          weight_npy_path = seg_npy_path.replace(cell_ext, new_ext)
          if filename.endswith(cell_ext) and not os.path.exists(weight_npy_path):
              cell_seg = np.load(seg_npy_path, allow_pickle=True)
              if isinstance(cell_seg, np.ndarray) and cell_seg.dtype == object and cell_seg.size == 1:
                  cell_seg = cell_seg.item()
              if isinstance(cell_seg, dict):
                  cell_seg = cell_seg["masks"]           
              ## start of "math" for creating these weight maps 
              if np.max(cell_seg) < 1:
                  rescale_mask = np.ones((cell_seg.shape[0], cell_seg.shape[1]), dtype = np.float32)
              else:
                  hspcs_binary = (cell_seg > 0).astype(int)
                  hspcs_mask, _, _ = relabel_sequential(cell_seg) ## b/c crops may not be sequential
                  hspcs_objs = find_objects(hspcs_mask)
                  
                  ## creating areas where appropiate to have weights greater than 1 
                  hspcs_inv = cv2.bitwise_not(hspcs_binary)
                  hspcs_surround = dilation(hspcs_binary, footprint_rectangle((20, 20)))
                  hspcs_ring = cv2.bitwise_and(hspcs_inv, hspcs_surround)
                  hspcs_ring = hspcs_ring.astype(np.uint8)
                
                  ## storage for weights 
                  weighted_mask = np.zeros((hspcs_mask.shape[0], hspcs_mask.shape[1]), dtype = np.float32)
                
                  for idx,obj in enumerate(hspcs_objs):
                      if obj is None:
                          continue
                        
                      new_image = np.zeros_like(hspcs_mask)
                      new_image[obj[0].start:obj[0].stop,obj[1].start:obj[1].stop] = hspcs_binary[obj]
                
                      inverted = np.where(new_image == 0, 1, 0).astype(np.uint8)
                
                      distance = distance_transform_edt(inverted)
                      w = np.zeros((distance.shape[0],distance.shape[1]), dtype=np.float32)
                      w1 = np.zeros((distance.shape[0],distance.shape[1]), dtype=np.float32)
                
                      for i in range(distance.shape[0]):
                
                          for j in range(distance.shape[1]):
                
                              if distance[i, j] != 0:
                                  w[i, j] = 1.*np.exp((-1 * (distance[i,j]) ** 2) / (2 * (sigma ** 2)))
                              else:
                
                                  w[i, j] = 1
                
                          ## only weights in areas close to cells -- but not in ROIs
                          weighted_mask = cv2.add(weighted_mask, w, mask = hspcs_ring)
                
                  # range is 1-max 
                  full_weight_mask = np.clip(weighted_mask, 1, weighted_mask.max())
                
                  norm_weight_mask = (full_weight_mask - full_weight_mask.min()) / (full_weight_mask.max() - full_weight_mask.min())
                  ## creating file mask where heighest value is heighest value of pos weight
                  rescale_mask = (norm_weight_mask)*(maximum - 1) + 1
                  rescale_mask[hspcs_binary == 1] = maximum
                  ## saving mask as 2d np(float32) array 
                  rescale_mask = rescale_mask.astype(np.float32)
                  np.save(weight_npy_path, rescale_mask)

                  if print_img:
                      import matplotlib
                      matplotlib.use('Agg')   
                      import matplotlib.pyplot as plt 

                      plt.imshow(rescale_mask, cmap='plasma')
                      plt.show()
