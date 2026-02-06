import os
import shutil
import re
import random
from math import sqrt, isnan
from statistics import stdev
import numpy as np
import pandas as pd
import cv2
import math
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import Resize, InterpolationMode, Grayscale
from typing import Optional, Union, Any, Dict, Literal, Sequence
import shutil
from pathlib import Path
from torchvision.io import decode_image, ImageReadMode

# scipy/skimage
from scipy.spatial.distance import cdist
from scipy.ndimage import label as ndi_label, distance_transform_edt, find_objects
from scipy.optimize import linear_sum_assignment
from skimage.measure import label as sk_label, regionprops
from skimage.io import imread
from skimage.morphology import remove_small_objects, dilation, footprint_rectangle
from skimage.segmentation import relabel_sequential, watershed
from skimage.feature import peak_local_max
import scipy.ndimage as ndi
from skimage.color import rgb2gray
from scipy.ndimage import convolve
from scipy.sparse import csr_matrix 

from . import a01_img_mask_preproc as prp
from .a08_io_utils import path_to_np_rgbconv, _require_nd2

## TAKEN FROM CELLPOSE --------------------------------------------------------
## Repo: https://github.com/MouseLand/cellpose/blob/main/cellpose/metrics.py
## Copyright © 2025 Howard Hughes Medical Institute, Authored by Carsen Stringer, 
## Michael Rariden and Marius Pachitariu.

def _label_overlap(masks_true, masks_pred):
    # ensure integer label images
    masks_true = np.asarray(masks_true)
    masks_pred = np.asarray(masks_pred)
    if not np.issubdtype(masks_true.dtype, np.integer):
        masks_true = masks_true.astype(np.int32, copy=False)
    if not np.issubdtype(masks_pred.dtype, np.integer):
        masks_pred = masks_pred.astype(np.int32, copy=False)

    n_true = int(masks_true.max()) + 1   # cast to Python int
    n_pred = int(masks_pred.max()) + 1

    return csr_matrix(
        (np.ones(masks_true.size, dtype=np.int32),
         (masks_true.ravel(), masks_pred.ravel())),
        shape=(n_true, n_pred),
        dtype=np.int32,
    )
    
                      
def average_precision(masks_true, masks_pred, threshold=[0.5, 0.75, 0.9]):
    """
    Average precision estimation: AP = TP / (TP + FP + FN)

    This function is based heavily on the *fast* stardist matching functions
    (https://github.com/mpicbg-csbd/stardist/blob/master/stardist/matching.py)

    Args:
        masks_true (list of np.ndarrays (int) or np.ndarray (int)):
            where 0=NO masks; 1,2... are mask labels
        masks_pred (list of np.ndarrays (int) or np.ndarray (int)):
            np.ndarray (int) where 0=NO masks; 1,2... are mask labels

    Returns:
        ap (array [len(masks_true) x len(threshold)]):
            average precision at thresholds
        tp (array [len(masks_true) x len(threshold)]):
            number of true positives at thresholds
        fp (array [len(masks_true) x len(threshold)]):
            number of false positives at thresholds
        fn (array [len(masks_true) x len(threshold)]):
            number of false negatives at thresholds
    """
    not_list = False
    if not isinstance(masks_true, list):
        masks_true = [masks_true]
        masks_pred = [masks_pred]
        not_list = True
    if not isinstance(threshold, list) and not isinstance(threshold, np.ndarray):
        threshold = [threshold]

    if len(masks_true) != len(masks_pred):
        raise ValueError(
            "metrics.average_precision requires len(masks_true)==len(masks_pred)")

    ap = np.zeros((len(masks_true), len(threshold)), np.float32)
    tp = np.zeros((len(masks_true), len(threshold)), np.float32)
    fp = np.zeros((len(masks_true), len(threshold)), np.float32)
    fn = np.zeros((len(masks_true), len(threshold)), np.float32)
    n_true = np.array([len(np.unique(mt)) - 1 for mt in masks_true])
    n_pred = np.array([len(np.unique(mp)) - 1 for mp in masks_pred])

    for n in range(len(masks_true)):
        #_,mt = np.reshape(np.unique(masks_true[n], return_index=True), masks_pred[n].shape)
        if n_pred[n] > 0:
            iou = _intersection_over_union(masks_true[n], masks_pred[n])[1:, 1:]
            for k, th in enumerate(threshold):
                tp[n, k] = _true_positive(iou, th)
        fp[n] = n_pred[n] - tp[n]
        fn[n] = n_true[n] - tp[n]
        ap[n] = tp[n] / (tp[n] + fp[n] + fn[n])

    if not_list:
        ap, tp, fp, fn = ap[0], tp[0], fp[0], fn[0]
    return ap, tp, fp, fn


def _intersection_over_union(masks_true, masks_pred):
    """Calculate the intersection over union of all mask pairs.

    Parameters:
        masks_true (np.ndarray, int): Ground truth masks, where 0=NO masks; 1,2... are mask labels.
        masks_pred (np.ndarray, int): Predicted masks, where 0=NO masks; 1,2... are mask labels.

    Returns:
        iou (np.ndarray, float): Matrix of IOU pairs of size [x.max()+1, y.max()+1].

    How it works:
        The overlap matrix is a lookup table of the area of intersection
        between each set of labels (true and predicted). The true labels
        are taken to be along axis 0, and the predicted labels are taken
        to be along axis 1. The sum of the overlaps along axis 0 is thus
        an array giving the total overlap of the true labels with each of
        the predicted labels, and likewise the sum over axis 1 is the
        total overlap of the predicted labels with each of the true labels.
        Because the label 0 (background) is included, this sum is guaranteed
        to reconstruct the total area of each label. Adding this row and
        column vectors gives a 2D array with the areas of every label pair
        added together. This is equivalent to the union of the label areas
        except for the duplicated overlap area, so the overlap matrix is
        subtracted to find the union matrix.
    """
    if masks_true.size != masks_pred.size:
        raise ValueError("masks_true.size != masks_pred.size")
    overlap = _label_overlap(masks_true, masks_pred)
    overlap = overlap.toarray()
    n_pixels_pred = np.sum(overlap, axis=0, keepdims=True)
    n_pixels_true = np.sum(overlap, axis=1, keepdims=True)
    iou = overlap / (n_pixels_pred + n_pixels_true - overlap)
    iou[np.isnan(iou)] = 0.0
    return iou


def _true_positive(iou, th):
    """Calculate the true positive at threshold th.

    Args:
        iou (float, np.ndarray): Array of IOU pairs.
        th (float): Threshold on IOU for positive label.

    Returns:
        tp (float): Number of true positives at threshold.

    How it works:
        (1) Find minimum number of masks.
        (2) Define cost matrix; for a given threshold, each element is negative
            the higher the IoU is (perfect IoU is 1, worst is 0). The second term
            gets more negative with higher IoU, but less negative with greater
            n_min (but that's a constant...).
        (3) Solve the linear sum assignment problem. The costs array defines the cost
            of matching a true label with a predicted label, so the problem is to 
            find the set of pairings that minimizes this cost. The scipy.optimize
            function gives the ordered lists of corresponding true and predicted labels. 
        (4) Extract the IoUs from these pairings and then threshold to get a boolean array
            whose sum is the number of true positives that is returned. 
    """
    n_min = min(iou.shape[0], iou.shape[1])
    costs = -(iou >= th).astype(float) - iou / (2 * n_min)
    true_ind, pred_ind = linear_sum_assignment(costs)
    match_ok = iou[true_ind, pred_ind] >= th
    tp = match_ok.sum()
    return tp
####---------------------END OF CELLPOSE METRICS--------------------------######
   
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
        img, mask, image_path, padding, hw_og_dim, cht_binary, wgt_map = batch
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
                  if os.path.exists(weight_npy_path):
                      print(f"weight map saved: {os.path.basename(weight_npy_path)}")
      
                  if print_img:
                      import matplotlib
                      matplotlib.use('Agg')   
                      import matplotlib.pyplot as plt 

                      plt.imshow(rescale_mask, cmap='plasma')
                      plt.show()


def match_cells_to_rois_hungarian(cell_seg, 
                                  notperf_cell_indices, 
                                  notperf_roi_pairs, 
                                  min_pos_dis):

    from scipy.optimize import linear_sum_assignment
    from math import sqrt

    """
     one-to-one assignment between unmatched cells and ROI points using the hungrian cost-reduction algo
    args:
        cell_seg (np.ndarray): 2d cell segmentation groung truth
        notperf_cell_indices (list of paired terms): cell indices where there is not an exact match
        notperf_roi_pairs (list of paired terms): cell indices where there is not an exact match in point samples (ROI)
        min_pos_dis (flt): minimum distance between cell-center and point to be considered "matched" cell
    returns:
        used_cells: list of matched cell labels
        used_rois: list of matched (y, x) roi pairs
    """
    cell_centers = []
    for cell in notperf_cell_indices:
        ys, xs = np.where(cell_seg == cell)
        center_y = ys.mean()
        center_x = xs.mean()
        cell_centers.append((center_y, center_x))
    
    # cost matrix of distances
    cost_matrix = np.zeros((len(cell_centers), len(notperf_roi_pairs)), dtype=np.float32)

    for i, (cy, cx) in enumerate(cell_centers):
        for j, (ry, rx) in enumerate(notperf_roi_pairs):
            dist = sqrt((cy - ry)**2 + (cx - rx)**2)
            cost_matrix[i, j] = dist

    # optimal assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # apply threshold to filter out distant matches
    used_cells = []
    used_rois = []
    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i, j] <= min_pos_dis:
            used_cells.append(notperf_cell_indices[i])
            used_rois.append(notperf_roi_pairs[j])
    
    return used_cells, used_rois
import random
import numpy as np
xs, ys = [], []
for _ in range(0, 1000, 1):
    x = random.uniform(0,1000)
    y = random.uniform(0,1000)
    xs.append(x)
    ys.append(y)
roi_pairs_np = np.column_stack([xs, ys])

def rotate_points_like_skimage(pts_xy: np.ndarray, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    """
    Rotate (x,y) points around (cx,cy) so they align with skimage.rotate(img, angle_deg, center=(cx,cy)).
    Note: image coords have y pointing down, so we use -angle here.
    """
    pts = np.asarray(pts_xy, dtype=np.float32)
    th = -math.radians(angle_deg)  ## CCW rotation https://scikit-image.org/docs/0.23.x/api/skimage.transform.html#skimage.transform.rotate
    c, s = math.cos(th), math.sin(th)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    x_new = cx + c*dx - s*dy
    y_new = cy + s*dx + c*dy
    return np.column_stack([x_new, y_new])

def map_rois_full_to_canvas_simple(  # (N,2) as [[x,y],...] in ORIGINAL full image coords
    roi_xy_full: np.ndarray,
    row: pd.Series) -> np.ndarray:
    """
    Returns (N,2) int array of [(y_canvas, x_canvas), ...] on the assembled prob-map canvas.
        Required row fields (aliases allowed):
      flip_lr: bool
      rot_angle_deg or rot_angle: float (CCW, as used in skimage.rotate)
      cx or x_mask: float   (rotation center x)
      cy or y_mask: float   (rotation center y)
      full_W or orig_W or width_img: int (FULL image width; required if flip_lr=True)
      bb_minr, bb_minc, pad_minr, pad_minc: int
      patch_height: int
      cht_final_dim: int
    """
    def sget(names, *, required=True): ## function to get row value for many alias
        if isinstance(names, str):
            names = [names]
        for n in names:
            if n in row.index:
                return row[n]
        if required:
            raise KeyError(f"Missing required key (tried aliases): {names}")
        return None

    flip_lr       = bool(sget("flip_lr"))
    rot_angle_deg = float(sget(["rot_angle_deg", "rot_angle"], required=False) or 0.0)
    cx            = float(sget(["cx", "x_mask"]))
    cy            = float(sget(["cy", "y_mask"]))
    full_W        = sget(["full_W", "orig_W", "width_img"], required=False)
    if flip_lr and full_W is None:
        raise KeyError("flip_lr=True but row has no 'full_W'/'orig_W'/'width_img' (need FULL image width for flip).")
    full_W        = int(full_W) if full_W is not None else None
    center_r  = int(sget("center_r"))
    center_c  = int(sget("center_c"))
    patch_height  = int(sget("patch_height"))
    cht_final_dim = int(sget("cht_final_dim"))

    pts = np.asarray(roi_xy_full, dtype=np.float32)  # (x,y) in full-image coords

    # flip or rotate
    if flip_lr:
        # horizontal flip
        x = (full_W - 1) - pts[:, 0]
        y = pts[:, 1]
        pts_rot = np.column_stack([x, y])
    else:
        if abs(rot_angle_deg) > 1e-6: ## tolerance for small angles
            pts_rot = rotate_points_like_skimage(pts, cx, cy, rot_angle_deg)
        else:
            pts_rot = pts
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
    pad_minc = max(0, -bb_minc)
    # Clip bounding box coordinates to stay inside image
    bb_minr = max(0, bb_minr)
    bb_minc = max(0, bb_minc)

    ## translate back to original padding
    x_original = (pts_rot[:, 0] - bb_minc) + pad_minc ## CHECK THIS
    y_original = (pts_rot[:, 1] - bb_minr) + pad_minr ##CHECK THIS

    # 4) round + clip, and return as (y,x) for array indexing
    y_round = np.rint(y_original).astype(np.intp, copy=False)
    x_round = np.rint(x_original).astype(np.intp, copy=False)

    y = np.clip(y_round, 0, patch_height - 1)
    x = np.clip(x_round, 0, cht_final_dim - 1)
    print(y,x)
    return np.column_stack([y, x])

def cc_watershed_cellwise(
    img_np: np.ndarray,
    yb: np.ndarray,
    *,
    min_distance: int,
    thr_rel: float = 0.0,
):
    cc = sk_label(yb, return_num=False) ##  connected components
    out = np.zeros_like(cc, dtype=np.int32) ## output 

    next_id = 1 ## counter for ID
    sub_to_cc = {}  # optional: map new_id -> original cc label

    for lab in range(1, int(cc.max()) + 1):
        region = (cc == lab) ## only where at index
        if not np.any(region): ## skip if no pixels
            continue

        # only peaks inside this CC
        coords = peak_local_max(
            image=img_np,
            labels=region.astype(np.int32),
            min_distance=min_distance,
            threshold_rel=thr_rel,
            exclude_border=False,
        )

        # if 0 or 1 peak, keep as CC label
        if coords.shape[0] <= 1:
            out[region] = next_id
            sub_to_cc[next_id] = lab
            next_id += 1
            continue

        # many peaks -> watershed split INSIDE THIS CC ONLY
        local_max = np.zeros_like(region, dtype=bool)
        local_max[tuple(coords.T)] = True
        markers = ndi.label(local_max)[0]
        ws = watershed(-img_np, markers=markers, mask=region)
        
        # ws pieces written into new np out w/ new labels
        for k in range(1, int(ws.max()) + 1):
            out[ws == k] = next_id
            sub_to_cc[next_id] = lab
            next_id += 1

    return out, cc

def segment_cells_watershed_from_probs_rel(
    *,
    img_np: np.ndarray,
    y_probs: np.ndarray,
    cell_prob: float,
    med_cell_area: float,
    ninety_five_perc_area: float,
    cht_binary_np: Optional[np.ndarray] = None,
    thr_percentile: float = 75, ## percentile to 750th 
    minsize_frac_area: float = 0.05, ## minimal fraction area
    min_distance_frac_radius: float = 0.25, ## minimum frac of cell radius to count as diff points in watershed
    niter: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    if img_np.ndim == 3 and img_np.shape[-1] == 3:  # HWC 
        img_np = (0.2989 * img_np[..., 0] + 0.5870 * img_np[..., 1] + 0.1140 * img_np[..., 2]).astype(np.float32, copy=False)
    elif img_np.ndim == 3 and img_np.shape[0] == 3:  # CHW 
        img_np = (0.2989 * img_np[0] + 0.5870 * img_np[1] + 0.1140 * img_np[2]).astype(np.float32, copy=False)
    elif img_np.ndim != 2:
        raise ValueError(f"img_np must be 2D (or RGB 3-channel), got shape {img_np.shape}")
      
    if y_probs.shape != img_np.shape:
        raise ValueError(f"y_probs shape {y_probs.shape} must match img_np {img_np.shape}")

    ## binary mask from probs -- restrict to CHT, if possible
    yb = (y_probs >= float(cell_prob))
    if cht_binary_np is not None:
        if cht_binary_np.shape != yb.shape:
            raise ValueError("cht_binary_np must match probabilty shape")
        yb &= (cht_binary_np > 0)
        
    if med_cell_area is not None and math.isfinite(float(med_cell_area)):
        # remove small objects -- 4 is just  small for any cell to be confident
        min_size_px = max(4, int(round(minsize_frac_area * float(med_cell_area))))
    else:
        min_size_px = 4 

    yb = remove_small_objects(yb, min_size=min_size_px)

    if not np.any(yb):
        empty = np.zeros_like(yb, dtype=np.int32)

        return empty, empty, empty

    ## min_distance from fraction of cell radius
    cell_radius = float(np.sqrt(float(med_cell_area) / np.pi))
    min_distance = max(1, int(round(min_distance_frac_radius * cell_radius)))

    watershed_mask, cc_label_mask = cc_watershed_cellwise(
                                        img_np=img_np,
                                        yb=yb,
                                        min_distance=min_distance,
                                        thr_rel=thr_percentile,
    )
    fps_mask = fps_whole_one_img(
        wshd_mask=watershed_mask,
        img_np=img_np,
        med_cell_area=med_cell_area,
        ninety_five_perc_area=ninety_five_perc_area,
        niter=niter,
    )
    
    if cht_binary_np is not None:
        if cht_binary_np.shape != fps_mask.shape:
            raise ValueError("cht_binary_np must match fps_mask shape")
        fps_mask[cht_binary_np == 0] = 0

    return cc_label_mask, watershed_mask.astype(np.int32), fps_mask


def compute_annot_agreement_hungarian(roi_dir: str, 
                                      root_dir: str, 
                                      simp_npy: bool = False, 
                                      name_of_annotator = "johndoe",
                                      print_overlap_img = True, 
                                      min_pos_dis:int = 3,
                                      cellprob_threshold: float = 0.5, 
                                      med_cell_area: float = 9.5, 
                                      ninety_five_perc_area: float = 15.0,
                                      cht_rot_df: Optional[pd.DataFrame] = None,
                                      rgb_to_grey: str = "stdgreyconv",
                                      aug_type: str = "original",
                                      ground_truth: str = "roi_dir",
                                      save_dir: str = "roi_dir",
                                      comp_ext: str = "_probs.npy"):
    '''
    arg:
    roi_dir (str): path to file directory with .roi for images of interest 
    root_dir (str): path to file directory with _seg.npy for images of interest
    simp_npy (bol): if TRUE, _seg.npy file is not directory.item()
    name_of_annotator: name of whoever did .roi annotations -- Konur is our gt atm
    print_overlap_img (bol): print images that overlay masks according to agreement
    min_pos_dis (flt): minimum distance between center-center and point to consider same cell
    cht_rot_df(pd.DateFrame): pd.DF w/ rows ['center_x', 'center_y', 'angle']
    return:
    roi_dir/inter_human_agreement_results/NAME.csv -- csv with results
    '''
    from read_roi import read_roi_file
    import numpy as np
    from datetime import datetime
    import pandas as pd
    from math import sqrt
    import re
    import random
    
    if not os.path.exists(roi_dir):
      roi_dir = os.path.expanduser(roi_dir)
    if not os.path.exists(root_dir):
      root_dir = os.path.expanduser(root_dir)
  
    assert ground_truth == "roi_dir" or ground_truth == "root_dir", f"ground_truth variable ({ground_truth}) must be roi_dir or root_dir"
    assert save_dir == "roi_dir" or save_dir == "root_dir", f"save_dir variable ({ground_truth}) must be roi_dir or root_dir"
   
    ## saving date of testing
    mdy = datetime.now().strftime("%m%d%Y")

    ## save path for summmary stats csv
    if save_dir == "roi_dir":
        int_hum_dir = os.path.join(roi_dir, "inter_human_agreement_results")
    elif save_dir == "root_dir":
        int_hum_dir = os.path.join(root_dir, "inter_human_agreement_results")

    if not os.path.exists(int_hum_dir):
        os.makedirs(int_hum_dir)
    root_basename = os.path.basename(root_dir)
    csv_name = (f"interagreement_{name_of_annotator}_{mdy}_{root_basename}.csv")
    csv_path = os.path.join(int_hum_dir, csv_name)
    
    ## directionary for all results
    results = {}
    
    roi_terms = os.listdir(roi_dir)
    
    ## for Blaser lab filenames -- take out when submit
    def find_alt_match(file, alt_dir):
        alt_dir_terms = os.listdir(alt_dir)
        roi_basename = file.replace(".roi", "")
        roi_list = roi_basename.split("_")
        well = None
        date = None
        for r in roi_list:
            if re.match(r"\d{8}", r):
                date = r
            elif re.fullmatch(r"[A-Z]\d{1,2}", r):
                well = r
        for fls in alt_dir_terms:
            fls_list = fls.split("_")
            if well in fls_list and date in fls_list and fls.endswith("_seg.npy"):
                return os.path.join(alt_dir, fls)

    ## over-write if no dataframe to compare to _seg.npy g-t labelled 
    if cht_rot_df is None:
        comp_ext = "_seg.npy"
        
    saved_imgs = set() 

    for file in roi_terms:
        file_path = os.path.join(roi_dir, file)
        if file.endswith('.roi'):
            npy_path = os.path.join(root_dir, file.replace(".roi", comp_ext))
            if not os.path.exists(npy_path):
                npy_path = find_alt_match(file, root_dir)
          
            if npy_path and os.path.exists(npy_path):
                npy_name = os.path.basename(npy_path)
                basename = npy_name.replace(comp_ext, "")
                cht_path = npy_path.replace(comp_ext, "_mask.png")
                img_path = npy_path.replace(comp_ext, ".png")
                if comp_ext == "_probs.npy": ## need to now take _probs.npy
                    assert os.path.exists(img_path), f"{img_path} path does not exist"
                    img_np = path_to_np_rgbconv(path=img_path, rgb_to_grey=rgb_to_grey, aug_type=aug_type)
                    y_probs = np.load(npy_path, allow_pickle=True)
                if os.path.exists(cht_path):
                    cht_binary_t = decode_image(cht_path, mode=ImageReadMode.GRAY)
                    cht_binary_np = (cht_binary_t > 0).cpu().numpy().astype(np.uint8)
                    cht_binary_np = cht_binary_np.squeeze(0) 

                    ## FPS after watershed here is cell_seg!!!!
                    cc_label_mask, watershed_mask, cell_seg = segment_cells_watershed_from_probs_rel(
                                                              img_np=img_np,
                                                              y_probs=y_probs,
                                                              cht_binary_np=cht_binary_np,
                                                              cell_prob=cellprob_threshold,
                                                              med_cell_area=med_cell_area,
                                                              ninety_five_perc_area=ninety_five_perc_area
                                                              )
                                                              
                else:
                    cell_seg = np.load(npy_path, allow_pickle=True)
                    if not simp_npy:
                      cell_seg = cell_seg.item()
                      cell_seg = cell_seg["masks"]
                    
                ## loading in .roi to readable format    
                roi_loaded = read_roi_file(file_path)
                roi_basename = os.path.basename(file_path)
                root_name = roi_basename.replace(".roi","")
                roi_data = roi_loaded[root_name]

                def xy_to_yx_rounded_clipped(xy, H, W):
                    xs = np.clip(np.rint(xy[:, 0]).astype(int), 0, W - 1)
                    ys = np.clip(np.rint(xy[:, 1]).astype(int), 0, H - 1)
                    return np.column_stack([ys, xs])  # (y,x)
                  
                H,W = np.shape(cell_seg)
                roi_pairs_xy = np.column_stack([roi_data['x'], roi_data['y']]).astype(np.float32)

                # optionally rotate rois to match skimage-rotated images
                if cht_rot_df is not None:
                    row_df = cht_rot_df.loc[cht_rot_df["root_name"] == root_name]
                    assert not row_df.empty, "Cannot Map ROIS due to empty ROI row"
                    yx_pairs = map_rois_full_to_canvas_simple(
                            roi_xy_full=roi_pairs_xy,
                            row=row_df.iloc[0]) 
                      ## ensure rois are still in dims
                    yx_pairs[:, 0] = np.clip(yx_pairs[:, 0], 0, H - 1) 
                    yx_pairs[:, 1] = np.clip(yx_pairs[:, 1], 0, W - 1)
                else:
                    yx_pairs = xy_to_yx_rounded_clipped(roi_pairs_xy, H, W)

                np_roi_pairs = [tuple(yx) for yx in yx_pairs]  # (y,x)

                ## find overlap
                seen_labels = set()
                matched_cell_indices, notperf_cell_indices, notperf_roi_pairs = [], [], []
                
                for y, x in np_roi_pairs:
                    lab = cell_seg[y, x]
                    if lab != 0 and lab not in seen_labels:
                        matched_cell_indices.append(lab)
                        seen_labels.add(lab)
                    else:
                        notperf_roi_pairs.append((y, x))                
                ## find cells that do not have .roi points inside
                uniq = np.unique(cell_seg)
                uniq_cells = uniq[uniq != 0]  
                
                notperf_cell_indices = uniq_cells[np.isin(uniq_cells, matched_cell_indices, invert=True)]
                
                ## use hungarian to match -- minimize far distances
                used_cells, used_rois = match_cells_to_rois_hungarian(
                    cell_seg, notperf_cell_indices, notperf_roi_pairs, min_pos_dis
                )

                ## our actual not matches
                nomatch_cell_indices = [cell for cell in notperf_cell_indices if cell not in used_cells]
                nomatch_roi_pairs = [roi for roi in notperf_roi_pairs if roi not in used_rois]

                ### need to match sure that there is no inersection of these two sets
                assert len(set(matched_cell_indices).intersection(set(used_cells))) == 0

                ## calculate summary stats
                count_first_annotator = len(np.unique(cell_seg)) - 1 ##-1 for no 0
                count_second_annotator = len(np_roi_pairs)
                tp = len(matched_cell_indices) + len(used_cells)
    
                if ground_truth == "root_dir":
                    fp = len(nomatch_roi_pairs)
                    fn = len(nomatch_cell_indices)  ## no such thing as tn
                elif ground_truth == "roi_dir":
                    fp = len(nomatch_cell_indices)
                    fn = len(nomatch_roi_pairs)  ## no such thing as tn

                precision = tp / (tp + fp) if (tp+fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                iou = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
                results[root_name] = {
                        'count_first_annotator': count_first_annotator,
                        'count_second_annotator': count_second_annotator,
                        'nomatch_roi_pairs': nomatch_roi_pairs,
                        'nomatch_cell_indices': nomatch_cell_indices,
                        'tp': tp,
                        'fp': fp,
                        'fn': fn,
                        'precision': precision, 
                        'recall': recall,
                        'f1': f1, 
                        'iou': iou
                    }
                    
                if print_overlap_img:
                    out_png = os.path.join(int_hum_dir, f"{root_name}_oly.png")
                    # Save ONCE per root_name (or skip if file already exists)
                    if (root_name in saved_imgs) or os.path.exists(out_png):
                        continue
                
                    from PIL import Image
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    from matplotlib.colors import ListedColormap
                    import numpy as np
                
                    img_png = os.path.join(root_dir, f"{basename}.png")
                    img_tif = os.path.join(root_dir, f"{basename}.tif")
                
                    # Load image; ensure we close PIL handles
                    np_img = None
                    if os.path.exists(img_tif):
                        with Image.open(img_tif) as load_img:
                            np_img = np.asarray(load_img)
                    elif os.path.exists(img_png):
                        with Image.open(img_png) as load_img:
                            np_img = np.asarray(load_img)
                    else:
                        # fallback: make a 3-channel black background matching label HxW
                        H, W = cell_seg.shape[:2]
                        np_img = np.zeros((H, W, 3), dtype=np.uint8)
                
                    # Compute bbox from labels
                    ys, xs = np.where(cell_seg > 0)
                    if ys.size > 0:
                        minr, maxr = ys.min(), ys.max()
                        minc, maxc = xs.min(), xs.max()
                    else:
                        minr = minc = 0
                        maxr, maxc = cell_seg.shape[0] - 1, cell_seg.shape[1] - 1
                
                    # Expand bbox to include unmatched ROI points (if any)
                    crop_ok = (minr is not None) and (maxr is not None) and (minc is not None) and (maxc is not None)
                    if nomatch_roi_pairs:
                        # nomatch pairs are (y,x); convert for convenience
                        y_u = np.fromiter((y for y, _ in nomatch_roi_pairs), dtype=int)
                        x_u = np.fromiter((x for _, x in nomatch_roi_pairs), dtype=int)
                        if crop_ok:
                            minr = min(minr, int(np.min(y_u)))
                            minc = min(minc, int(np.min(x_u)))
                            maxr = max(maxr, int(np.max(y_u)))
                            maxc = max(maxc, int(np.max(x_u)))
                
                    # Clamp bbox to image bounds (slicing uses max exclusive, so +1)
                    H, W = cell_seg.shape[:2]
                    minr = int(np.clip(minr, 0, H - 1))
                    maxr = int(np.clip(maxr, 0, H - 1))
                    minc = int(np.clip(minc, 0, W - 1))
                    maxc = int(np.clip(maxc, 0, W - 1))
                
                    # Build overlay: 0=transparent, 1=matched (green), 2=unmatched cells (cyan)
                    overlay = np.zeros((H, W), dtype=np.uint8)
                    for i in matched_cell_indices:
                        overlay[cell_seg == i] = 1
                    for j in nomatch_cell_indices:
                        overlay[cell_seg == j] = 2
                
                    transparent_cmap = ListedColormap([
                        [0, 0, 0, 0],                 # 0: transparent
                        [0.05769, 0.98076, 0.30769, 1],  # 1: neon green
                        [0.0, 1.0, 1.0, 1.0],         # 2: cyan
                    ])
                
                    # Slice images to bbox (add +1 to include max index)
                    rr1, rr2 = minr, maxr + 1
                    cc1, cc2 = minc, maxc + 1
                    img_to_show = np_img[rr1:rr2, cc1:cc2] if np_img.ndim == 3 else np_img[rr1:rr2, cc1:cc2]
                    ovl_to_show = overlay[rr1:rr2, cc1:cc2]
                
                    fig, ax = plt.subplots(figsize=(10, 10))
                
                    # Show base image
                    ax.imshow(img_to_show)
                
                    # Overlay labels with transparency
                    ax.imshow(ovl_to_show, cmap=transparent_cmap, alpha=0.7)
                
                    # Plot unmatched ROI points (shift to crop coords)
                    handles = []
                    if nomatch_roi_pairs:
                        x_u_crop = x_u - cc1
                        y_u_crop = y_u - rr1
                        scat = ax.scatter(x_u_crop, y_u_crop, c='magenta', s=3, label='Unmatched ROIs')
                        handles.append(scat)
                
                    # Only add legend if something is labeled
                    if handles:
                        ax.legend(handles=handles, loc='upper right', frameon=True, fontsize=8)
                
                    ax.axis('off')
                    plt.tight_layout()
                    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.0)
                    plt.close(fig)
                    saved_imgs.add(root_name)

    rows = []
    ## initial counts 
    total_tp = total_fp = total_fn = total_count_one = total_count_two = 0
    for root_name, data in results.items():
        ## for summary row 
        total_tp += data['tp']
        total_fp += data['fp']
        total_fn += data['fn']
        total_count_one += data['count_first_annotator']
        total_count_two += data['count_second_annotator']
        
        row = {
              'root_name': root_name,
              'count_first_annotator': data['count_first_annotator'],
              'count_second_annotator': data['count_second_annotator'],
              'nomatch_roi_pairs': str(data['nomatch_roi_pairs']),
              'nomatch_cell_indices': str(data['nomatch_cell_indices']),
              'tp': data['tp'],
              'fp': data['fp'],
              'fn': data['fn'],
              'precision': data['precision'], 
              'recall': data['recall'],
              'f1': data['f1'], 
              'iou': data['iou']
                }
        rows.append(row)
            
    ## summary stats  
    summary_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    summary_recall= total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    summary_f1  = (2 * summary_precision * summary_recall) / (summary_precision + summary_recall) if (summary_precision + summary_recall) > 0 else 0
    summary_iou = (2 * total_tp) / (2 * total_tp + total_fp + total_fn) if (2 * total_tp + total_fp + total_fn) > 0 else 0
    summary_count_one = total_count_one / len(rows)
    summary_count_two = total_count_two / len(rows)
    print(f"Annotator 1 - Avg # of Cells : {summary_count_one:.2f}")
    print(f"Annotator 2 - Avg # of Cells : {summary_count_two:.2f}")
    print(f"Average Precision: {summary_precision:.2f}")
    print(f"Average Recall: {summary_recall:.2f}")
    print(f"Average F1: {summary_f1:.2f}")
    print(f"Average IOU: {summary_iou:.2f}")  
    
    summary_row = {
    'root_name': 'summary',
    'count_first_annotator': summary_count_one,
    'count_sec_annotator': summary_count_two,
    'matched_cell_ids': '',
    'unmatched_points': '',
    'unmatched_cell_ids': '',
    'tp': total_tp,
    'fp': total_fp,
    'fn': total_fn,
    'precision': summary_precision, 
    'recall': summary_recall,
    'f1': summary_f1, 
    'iou': summary_iou
    }
    ## saving summary stats as last row!
    rows.append(summary_row)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

def euclidean_dist(point, centroids):
    dist = np.sqrt(np.sum((point - centroids) ** 2, axis=1))
    return dist

def fps_split(region, med_cell_area, full_mask, start_index = 1, niter = 20):
    '''
    args:
    region: from regionprops -- should be one cell label w/ uniq integer
    med_cell_area:  for training: mean cell size of batch from ground truth
                     for testing: take from training batch
    start_index: index used in cell labelling
    full_mask (np.array): 0 like array of CC array
    niter (int): number of iterations of fps to find most "even" split of region
                - needed because fps starts w/ random seed
    returns:
      full_mask but w/ relabelled area at region label
    '''
    best_mask = None
    best_score = np.inf
    n_pos_cell = max(1, round(region.area / med_cell_area))
    coords = region.coords
    for itr in range(niter+1):
        fps = [coords[np.random.choice(len(coords))]]
        for _ in range(1, n_pos_cell):
            dists = cdist(coords, np.array(fps))
            min_dists = np.min(dists, axis=1)
            next_pt = coords[np.argmax(min_dists)]
            fps.append(next_pt)
            
        dists_all = cdist(coords, fps)
        nearest = np.argmin(dists_all, axis=1)
        ## finding those with less variance b/w proportions
        score = np.std(np.bincount(nearest, minlength = n_pos_cell))
        if score < best_score:
            best_score = score
            best_mask = nearest.copy()
    ## relabelling based on start_index
    for i, pt in enumerate(coords):
        full_mask[pt[0], pt[1]] = best_mask[i] + start_index
    ## need idx for next cells         
    return start_index + n_pos_cell, n_pos_cell 

def fps_whole_one_img(wshd_mask, 
                      img_np,
                      med_cell_area, 
                      ninety_five_perc_area,
                      niter = 20):
    '''
    args:
    wshd_mask: watershed mask from compute_instance
    med_cell_area (flt):  for training: mean cell size of batch from ground truth
                     for testing: take from training batch
    ninety_five_perc_area (flt):  same as above but 95th percentile of cell area  
    niter (int): number of iterations of fps to find most "even" split of region
                - needed because fps starts w/ random seed point
    returns:
      full_mask but w/ relabelled area at region label
    '''
    start_index = 1    
    wshd_mask_binary = (wshd_mask > 0).astype('int')
    props_wshd = regionprops(wshd_mask)
    after_fps_mask = np.zeros(wshd_mask_binary.shape, dtype=int)
    for p in props_wshd:
        minr, minc, maxr, maxc = p.bbox
        img_local = img_np[minr:maxr, minc:maxc]
        mask = np.zeros_like(img_local, dtype=bool)
        coords_shift = p.coords - np.array([minr, minc])
        mask[tuple(coords_shift.T)] = True
        peaks = peak_local_max(
            img_local,
            labels=mask.astype(np.uint8),
        )
        peak_count = peaks.shape[0]
        
        cond_mid = (2*med_cell_area < p.area < 50*med_cell_area) and (peak_count > 1)
        cond_large = (2.5*med_cell_area < p.area < 50*med_cell_area)
        
        if p.area > ninety_five_perc_area and (cond_mid or cond_large):
            start_index, n_pos_cell = fps_split(region = p, 
                                                full_mask = after_fps_mask, 
                                                med_cell_area = med_cell_area, 
                                                start_index = start_index, 
                                                niter = niter)
        else:
            for pt in p.coords: ## just relabelling to create unique labels
                after_fps_mask[pt[0], pt[1]] = start_index
            start_index += 1
    
    after_fps_mask, fw, inv = relabel_sequential(after_fps_mask)
    return after_fps_mask        

def is_instance_labeled(arr: np.ndarray, sample_cap: int = 1000) -> bool:
    """
    returns True if `arr` looks like an instance label image (0, 1,...N)
    accepts:
      - all zeros (empty label image)
      - binary {0,1}
      - multi-instance {0..N, N >= 2}
    """
    if arr is None:
        return False
    # integer or boolean arrays
    if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        return True  
    # float arrays that might hold integer-like labels
    if np.issubdtype(arr.dtype, np.floating):
        return False
    
    ## deafult is not instance
    return False  

def check_sigmoid(x, threshold: float = 0.95):
    """
    Apply sigmoid only if x does NOT already look like probabilities.

    - If x is integer/bool: return as-is.
    - If x is float and all finite and in [0,1]:
        - If it looks like a *mask* (mostly exactly 0/1), return as-is.
        - Else if enough values are strictly inside (0.01,0.99), assume already sigmoid and return.
    - Otherwise apply sigmoid.
    """
    if isinstance(x, torch.Tensor):
        if x.dtype in (torch.bool, torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            return x

        # sigmoid for all non-finite
        if not torch.isfinite(x).all():
            return torch.sigmoid(x)

        in_range = (x >= 0) & (x <= 1)
        if torch.all(in_range):
            # checking if binary mask
            prop_binary = ((x == 0) | (x == 1)).float().mean()
            if prop_binary > 0.98:
                return x

            prop_midrange = ((x > 0.01) & (x < 0.99)).float().mean()
            if prop_midrange > threshold:
                return x

        return torch.sigmoid(x)

    elif isinstance(x, np.ndarray):
        # integer/bool arrays: leave alone
        if np.issubdtype(x.dtype, np.integer) or x.dtype == np.bool_:
            return x

        # only should be float arrays if need transformation
        if not np.issubdtype(x.dtype, np.floating):
            return x

        if not np.isfinite(x).all():
            return 1.0 / (1.0 + np.exp(-x))

        in_range = (x >= 0) & (x <= 1)
        if np.all(in_range):
            prop_binary = np.mean((x == 0) | (x == 1))
            if prop_binary > 0.98:
                return x

            prop_midrange = np.mean((x > 0.01) & (x < 0.99))
            if prop_midrange > threshold:
                return x

        # sigmoid (simple; can swap for stable sigmoid if needed)
        return 1.0 / (1.0 + np.exp(-x))

    else:
        raise TypeError("Input must be a torch.Tensor or numpy.ndarray")

def randomized_label_map(label_image: np.ndarray, seed: int = 42):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    import numpy as np

    """
    Remap each non-zero label in `label_image` to a unique random value in [0, 1).
    Zeros remain zeros.
    """
    unique_labels = np.unique(label_image)
    labels_to_shuffle = unique_labels[unique_labels != 0]

    rng = np.random.default_rng(seed)
    # changed: sample floats in [0,1) no 255 limit
    new_values = rng.random(len(labels_to_shuffle))

    # changed: map to floats (and background to 0.0)
    label_remap = {0: 0.0}
    label_remap.update(zip(labels_to_shuffle.tolist(), new_values.tolist()))

    # changed: produce float array directly (no uint8, no /255)
    remapped_flt = np.vectorize(label_remap.get, otypes=[float])(label_image)

    cmap = plt.get_cmap("nipy_spectral")
    remapped_color = cmap(remapped_flt)

    remapped_255 = (remapped_color[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(remapped_255, mode="RGB")
  
## function for instance segmenation approaches 
def compare_instance_seg(y_pred, 
                         img, 
                         mask, 
                         image_path, 
                         cht_binary, 
                         thresholds, 
                         epoch, 
                         train_test,
                         cellprob_thresholds: list  = [0.5],
                         med_cell_area: float = 9, 
                         ninety_five_perc_area: float = 14, 
                         rgb_to_grey: str = "stdgreyconv",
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
        ninety_five_perc_area (flt): 95th percentile in cell size
        save_prob_maps (bol): save probability maps of model
        save_fps_dir (str): directory to save images of instance segementation procured 
                            through CC and FPS proccesses
    Output:
        metrics_df (): metrics (ap, tp, fn, fp) in df by threshold and instance seg approach
            3 approaches: 1. cellpose compute_masks, 2. connected components, 3. cc + watershed formula
    '''
    all_metrics = [] ## where all dictionaries will be appended to
    cell_areas = [] ## all cell areas
    if mask is not None and med_cell_area is None and ninety_five_perc_area is None:
        med_cell_area, ninety_five_perc_area = calc_med_cell_p95(mask=mask,
                                                                 med_cell_area=med_cell_area,
                                                                 ninety_five_perc_area=ninety_five_perc_area)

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
            img_np = ig.cpu().numpy().squeeze() ## squeeze so no (1,1024,1024)
        elif isinstance(ig, np.ndarray):
            img_np = ig.squeeze()
        else:
            raise TypeError("image type is {type(ig)} not np.ndarray or .Tensor")   
        
        if mk is not None:
            if isinstance(mk, torch.Tensor):
                mask_np = mk.cpu().numpy().squeeze()
            elif isinstance(mk, np.ndarray):
                mask_np = mk.squeeze()
            else:
                raise TypeError("mask_np type is {type(mk)} not np.ndarray or .Tensor")   
                  ## since cropping -- need to relabel the crops
            if not np.issubdtype(mask_np.dtype, np.integer):
                mask_np = mask_np.astype(np.int32)
            mask_np, _, _ = relabel_sequential(mask_np)

        if cht_bin is not None:
            if isinstance(cht_bin, torch.Tensor):
                cht_binary_np = cht_bin.cpu().numpy().squeeze()
            elif isinstance(cht_bin, np.ndarray):
                cht_binary_np = cht_bin
            else:
                raise TypeError("cht binary type is {type(cht_bin)} not np.ndarray or .Tensor")   
            cht_binary_np = cht_binary_np.squeeze()
            if cht_binary_np.ndim == 3:
                if cht_binary_np.shape[0] == 1:      # (1,H,W)
                    cht_binary_np = cht_binary_np[0]
                elif cht_binary_np.shape[-1] == 1:   # (H,W,1)
                    cht_binary_np = cht_binary_np[..., 0]
                else:
                    raise ValueError(f"Expected single-channel mask, got shape {cht_binary_np.shape}")
            if cht_binary_np.ndim != 2:
                raise ValueError(f"Expected 2D mask after squeezing, got shape {cht_binary_np.shape}")
            if np.issubdtype(cht_binary_np.dtype, np.floating):
                cht_binary_np = np.rint(cht_binary_np).astype(np.int32, copy=False)
            
            cht_binary_np = (cht_binary_np > 0).astype(np.uint8)
        else:
            cht_binary_np = None

        if isinstance(ypd, torch.Tensor):
            y_probs = check_sigmoid(ypd)
            y_probs = y_probs.detach().cpu().numpy()  ## cleaning up y_pred to be binary label
            y_probs = y_probs.squeeze()
        elif isinstance(ypd, np.ndarray):
            y_probs = ypd.squeeze()
        else:
            raise TypeError("y_probs map type is {type(ypd)} not np.ndarray or .Tensor")   
        
        if save_prob_maps:
            probs_path = str(Path(im_pth).with_suffix("")) + "_probs.npy"
            np.save(probs_path, y_probs)
            assert os.path.exists(probs_path), f"probs_path {probs_path} did not save"

        if cht_bin is not None and y_probs.shape != cht_binary_np.shape:
            raise ValueError(f"predicted labels {y_probs.shape} and CHT masks {cht_binary_np.shape} must be same shape")
        
        if is_instance_labeled(y_probs):
            inst_seg = y_probs
            if cht_bin is not None:
                if isinstance(cht_binary_np, np.ndarray):
                  inst_seg[cht_binary_np == 0] = 0
                  
            if mk is None:
                print(f"min: {np.min(inst_seg)} max: {np.max(inst_seg)}")

                all_max_feret_diams = []
                all_min_ax_lens = []
                for i in regionprops(inst_seg):
                    all_max_feret_diams.append(i.feret_diameter_max) 
                    all_min_ax_lens.append(i.minor_axis_length) ## approx lower minimum
                sd_max_feret = stdev(all_max_feret_diams) if len(all_max_feret_diams) > 1 else None
                sd_min_ax_len = stdev(all_min_ax_lens) if len(all_min_ax_lens) > 1 else None
                avg_max_feret = sum(all_max_feret_diams) / len(all_max_feret_diams) if len(all_max_feret_diams) > 0 else None
                avg_min_ax_len = sum(all_min_ax_lens) / len(all_min_ax_lens) if len(all_min_ax_lens) > 0 else None
                cell_count = len(np.unique(inst_seg)) - 1 
                cell_max = np.max(inst_seg)
                metric_dict = {
                  "file": img_name,
                  "method": "connected_comp_fps",
                  "cellprob_threshold": float("nan"),
                  "cell_count": cell_count,
                  "sd_max_feret": sd_max_feret,
                  "sd_min_ax_len": sd_min_ax_len,
                  "avg_max_feret": avg_max_feret,
                  "avg_min_ax_len": avg_min_ax_len,
                }
                all_metrics.append(metric_dict)
            else:    
                for thresh in thresholds:
                    ap, tp, fp, fn = map(float, average_precision(mask_np, inst_seg, threshold=thresh))
                    metric_dict = {
                        "file": img_name,
                        "threshold": thresh,
                        "cellprob_threshold": float("nan"),
                        "epoch": epoch,
                        "inst_seg_type": "NA",
                        "train_test": train_test,
                        "ap": ap,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn
                        }
                    all_metrics.append(metric_dict)
            metrics_df = pd.DataFrame(all_metrics) ## df with all results per batch 
        else:  
            ## make sure only predicted cells are in cht  
            for cell_prob in cellprob_thresholds:
                cc_label_mask, watershed_mask, fps_mask = segment_cells_watershed_from_probs_rel(
                                                          img_np=img_np,
                                                          y_probs=y_probs,
                                                          cell_prob=cell_prob, ##iterate thru
                                                          cht_binary_np=cht_binary_np,
                                                          med_cell_area=med_cell_area,
                                                          ninety_five_perc_area=ninety_five_perc_area
                                                          )

                if mk is None:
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
                    inst_masks =  {
                    "connected_comp": cc_label_mask,
                    "watershed_min_4": watershed_mask,
                    "fps": fps_mask,
                    }
                    
                    for name, array in inst_masks.items(): 
                        for thresh in thresholds:
                            ap, tp, fp, fn = map(float, average_precision(mask_np, array, threshold=thresh))
                            all_metrics.append({
                                "file": img_name,
                                "threshold": float(thresh),
                                "cellprob_threshold": float(cell_prob),
                                "epoch": int(epoch),
                                "inst_seg_type": name,
                                "train_test": train_test,
                                "ap": ap,
                                "tp": tp,
                                "fp": fp,
                                "fn": fn,                            
                                })

        if save_fps_dir is not None:
            splatter_img = randomized_label_map(inst_seg if is_instance_labeled(y_probs) else fps_mask)  # PIL
        
            base_img = Image.open(im_pth)
            if base_img.mode != "RGB":
                base_img = base_img.convert("RGB")
            if splatter_img.mode != "RGB":
                splatter_img = splatter_img.convert("RGB")
        
            base = os.path.splitext(os.path.basename(im_pth))[0]
            save_path = os.path.join(save_fps_dir, f"{base}_cellseg.png")
        
            w = max(base_img.width, splatter_img.width)
            h = base_img.height + splatter_img.height
        
            canvas = Image.new("RGB", (w, h), (0, 0, 0))
            canvas.paste(base_img, (0, 0))
            canvas.paste(splatter_img, (0, base_img.height))
            canvas.save(save_path)
        
            canvas.close()
            base_img.close()
            splatter_img.close()
                
    metrics_df = pd.DataFrame(all_metrics) ## df with all results per batch 
    return metrics_df, med_cell_area, ninety_five_perc_area

def dice_by_threshold(prob_map: torch.Tensor, 
                     mask: torch.Tensor, 
                     thresholds = [0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]):
    """
    args:
        prob_map (tensor): sigmoid probabilities (B, 1, H, W)
        mask (tensor): ground truth binary masks (B, 1, H, W)
        thresholds (list): testing thresholds
    return:
        dict: {threshold: average_dice}
    """
    prob_sigmoid = torch.sigmoid(prob_map)
    dice_scores = {}
    for t in thresholds:
        pred_bin = (prob_sigmoid > t).float()
        intersection = (pred_bin * mask).sum(dim=(1, 2, 3))
        union = pred_bin.sum(dim=(1, 2, 3)) + mask.sum(dim=(1, 2, 3))
        dice = (2.0 * intersection + 1e-6) / (union + 1e-6)
        dice_scores[t] = dice.mean().item()
    return dice_scores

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
          raise ValueError("Mismatch between cell and prediction shape")
          return 0
        bool_cell_mask = (cell_mask > 0)
        bool_mask_pred = (mask_pred > 0)
        intersection = np.sum(np.logical_and(bool_mask_pred, bool_cell_mask)) ## intersection of binary 1s overlap
        pred_size = np.sum(bool_cell_mask) # number of 1s in cell mask
        return intersection / pred_size if pred_size > 0 else 0 


    pred_mask = mask.cpu().detach().squeeze().numpy()
    pred_mask = (pred_mask > 0).astype(np.uint8)
    target_h, target_w = pred_mask.shape

    path_dir, filename = os.path.split(image_path)
    base, _ = os.path.splitext(filename)  # no original extension
    seg_npy_path = os.path.join(path_dir, f"{base}_seg.npy")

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
        shrink_mask = Resize((target_h, target_w), interpolation=InterpolationMode.NEAREST)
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
  
def comp_true_false(x):
    if x is None or (isinstance(x, float) and isnan(x)): return None
    if isinstance(x, bool): return x
    if isinstance(x, (int, float)): return x != 0
    s = str(x).strip().lower()
    if s in {'1','true','yes','y','t','on'}: return True
    if s in {'0','false','no','n','f','off'}: return False
    return None
      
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

    resize_square_mask = Resize((large_square_height, large_square_height), interpolation=InterpolationMode.NEAREST)
    large_square_pred_mask = resize_square_mask(pil)
    
    # back to numpy, and restore 0/1 or 0/1/2/3/4/...N for cells
    large_square_pred_mask_np = np.array(large_square_pred_mask)
      
    y0, y1 = prev_top_pad, prev_top_pad + og_dimensions[1]
    x0, x1 = prev_left_pad, prev_left_pad + og_dimensions[0]
    og_image = large_square_pred_mask_np[y0:y1, x0:x1]
    return(og_image)

import os
import shutil
import numpy as np
from PIL import Image

def gen_original_dimension_mask_batchwise(
    y_pred, 
    paths, 
    padding, 
    hw_og_dim, 
    cellprob_threshold=0.5,
    down_path=None,
):
    """
    y_pred (Tensor[B,...]): model outputs for B images
    paths (List[str] length B): original image filepaths
    padding (Tensor[B,4]): per-sample (left,top,right,bottom)
    hw_og_dim (Tensor[B,2]): per-sample (orig_w,orig_h)
    down_path (str or None): optional subdirectory name under each image dir
                             where outputs (and copied originals) are written.
    """
    for pred, pad, og, path in zip(y_pred, padding, hw_og_dim, paths):
        left, top, right, bottom = pad.tolist()
        orig_w, orig_h = og.tolist()
        # generate mask from prediction
        mask = gen_original_dimension_mask(
            pred_mask=pred,
            og_dimensions=(orig_w, orig_h),
            padding=(left, top, right, bottom),
            cellprob_threshold=cellprob_threshold,
        )

        # path into directory + filename + base name
        path_dir, filename = os.path.split(path)
        base, _ = os.path.splitext(filename) ## take out original extension
        
        ## output directory choice
        if down_path is not None:
            out_dir = os.path.join(path_dir, down_path)
        else:
            out_dir = path_dir
        os.makedirs(out_dir, exist_ok=True)

        # Optionally copy the original image into out_dir
        if down_path is not None:
            copied_img_path = os.path.join(out_dir, filename)
            if not os.path.exists(copied_img_path):
                shutil.copy(path, copied_img_path)

        # mask is always saved as _mask.png:
        mask_path = os.path.join(out_dir, f"{base}_mask.png")
        Image.fromarray(mask).save(mask_path)

        # print if mask has valid dims and was saved
        if np.max(mask) > 254 and os.path.exists(mask_path):
            print(f"Successfully saved mask for {filename}")

def copy_new_dir_filewise(tf_df: pd.DataFrame, new_dir, src_col="file_full", flag_col="useable"):
    dst = Path(new_dir).expanduser()
    dst.mkdir(parents=True, exist_ok=True)

    # Use your function to interpret truthiness
    sel = tf_df[flag_col].map(lambda v: comp_true_false(v) is True).fillna(False)

    for p in tf_df.loc[sel, src_col].dropna().astype(str):
        pth = Path(p).expanduser()
        dst_pth = dst / pth.name
        if (
            pth.exists()
            and not dst_pth.exists()
            and pth.suffix.lower() in (".png", ".nd2")
        ):
            shutil.copy2(pth, dst_pth)
        elif pth.exists() and pth.suffix.lower() in (".tif", ".tiff", ".jpg", ".jpeg"): 
            with Image.open(pth) as im:
                if im.mode != "RGB":
                    im = im.convert("RGB")
                im.save((dst / f"{pth.stem}.png"), format="PNG", optimize=True)

def copy_new_dir(old_dir, new_dir, needed_exts = None, tf_dict = None):
    """
    Copy all files from old_dir to new_dir if they are different directories.
    """
    from pathlib import Path
    from PIL import Image
    import shutil

    old_dir = Path(old_dir).expanduser().resolve()
    new_dir = Path(new_dir).expanduser().resolve()

    if old_dir == new_dir: ## make sure not same folder
        return new_dir

    new_dir.mkdir(parents=True, exist_ok=True)
    if tf_dict is not None:
        iter_filenames = [
            key
            for d in tf_dict if isinstance(d, dict)
            for key, val in d.items()
            if val is True
        ]
        iter_files = [
            (old_dir / name) for name in iter_filenames
            if isinstance(name, (str, Path)) and (old_dir / name).is_file()
        ]
    else:
        iter_files = [p for p in old_dir.iterdir() if p.is_file()]
        
    for file_path in iter_files:
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        basename = file_path.stem
        dst_path = new_dir / file_path.name
        if (ext == ".png" or ext == ".nd2") and not dst_path.exists(): ## added nd2 here
            if needed_exts:
                if not all((old_dir / f"{basename}{n}").exists() for n in needed_exts):
                    continue
            shutil.copy2(file_path, dst_path)
            if needed_exts:
                for n in needed_exts:
                    shutil.copy2((old_dir / f"{basename}{n}"), (new_dir / f"{basename}{n}"))
        elif ext in (".tif", ".tiff", ".jpg", ".jpeg"):
            if needed_exts:
                if not all((old_dir / f"{basename}{n}").exists() for n in needed_exts):
                    continue
            try:
                with Image.open(file_path) as im:
                    im.save((new_dir / f"{basename}.png"), format="PNG", optimize=True)
                if needed_exts:
                    for n in needed_exts:
                        shutil.copy2((old_dir / f"{basename}{n}"), (new_dir / f"{basename}{n}"))
            except Exception as e:
                print(f"Failed to convert to png {file_path}: {e}")
    ## now generate _mask.png images from .json for CHT annotations
    prp.gen_all_labelme(str(new_dir))          

def get_model_path(model_pth, model_root, hf_id, hf_repo):
    ## for loading models 
    from huggingface_hub import hf_hub_download
    from pathlib import Path
    
      ## default for 'none' arg in finetune_unet
    if model_pth is None:
        return None
      
    if (Path(model_root) / model_pth).exists():
        ph = Path(model_root / model_pth)
    else:
        ph = hf_hub_download(repo_id = f"{hf_id}/{hf_repo}", filename = str(model_pth))
    return ph  

  
def one_channel_mip_nd2(
    file: str,
    nd2_rgb_index: str = "GR",
    bit_depth: int = 12,
    out_mode: Literal["float01", "uint16"] = "uint16",
) -> np.ndarray:
    nd2 = _require_nd2()
    arr = nd2.imread(str(file))  # (Z, C, Y, X)

    if arr.ndim != 4:
        raise ValueError(f"Expected (Z, C, Y, X), got shape {arr.shape}")
    Z, C, Y, X = arr.shape
    if len(nd2_rgb_index) != C:
        raise ValueError(f"nd2_rgb_index length {len(nd2_rgb_index)} must equal #channels C={C}")

    nd2_rgb_index = nd2_rgb_index.upper()
    color_to_idx = {"R": 0, "G": 1, "B": 2}
    for ch in nd2_rgb_index:
        if ch not in color_to_idx:
            raise ValueError(f"nd2_rgb_index can only contain R/G/B, got {nd2_rgb_index!r}")

    maxv = (1 << bit_depth) - 1      # 4095 for 12-bit
    shift = 16 - bit_depth           # 4 for 12-bit

    if out_mode == "float01":
        rgb = np.zeros((Y, X, 3), dtype=np.float32)
    else:
        rgb = np.zeros((Y, X, 3), dtype=np.uint16)

    for nd2_chan_i, letter in enumerate(nd2_rgb_index):
        rgb_chan = color_to_idx[letter]
        mip = np.max(arr[:, nd2_chan_i, :, :], axis=0)  # (Y,X)

        if out_mode == "float01":
            # 12-bit -> float in [0,1]
            mip01 = np.clip(mip, 0, maxv).astype(np.float32) / float(maxv)
            rgb[..., rgb_chan] = mip01
        else:
            # keep 12-bit info, but store in 16-bit container for PNG/viewers
            mip12 = np.clip(mip, 0, maxv).astype(np.uint16)
            rgb[..., rgb_chan] = (mip12 << shift)  # 0..4095 -> 0..65520

    return rgb


def export_nd2_channel_mips(
    nd2_dir,
    out_dir=None,
    nd2_rgb_index: str = "GR",      # ND2 channel0->G, channel1->R (your Nikon 2ch)
    bit_depth: int = 12,
    verbose: bool = True,
    save_rgb_u8: bool = True,   # Windows-friendly composite
):
    nd2_dir = Path(nd2_dir)
    out_dir = nd2_dir if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nd2_files = sorted(f for f in nd2_dir.iterdir() if f.suffix.lower() == ".nd2")
    if verbose:
        print(f"Found {len(nd2_files)} ND2 files in {nd2_dir}")

    widths = []
    for f in nd2_files:
        # 16-bit RGB array (Y,X,3), channels scaled to 0..65535 where present
        rgb16 = one_channel_mip_nd2(
            file=str(f),
            nd2_rgb_index=nd2_rgb_index,
            bit_depth=bit_depth,
            out_mode="uint16",
        )

        if rgb16.ndim != 3 or rgb16.shape[2] != 3:
            raise ValueError(f"Expected (Y,X,3), got {rgb16.shape} for {f.name}")

        h, w, _ = rgb16.shape
        widths.append(w)

        # Save  8-bit RGB for Windows viewer
        if save_rgb_u8:
            # convert 16-bit -> 8-bit by dividing by 257 (~65535/255)
            rgb_u8 = (rgb16 / 257).astype(np.uint8)
            Image.fromarray(rgb_u8, mode="RGB").save(out_dir / f"{f.stem}.png")

        #  Save per-channel 16-bit images are actually (12 bit images)
        Image.fromarray(rgb16, mode="I;16").save(out_dir / f"{f.stem}_full.png")

    new_cht_final_dim = int(np.percentile(widths, 95)) if widths else 0
    print(f"Changing CHT final dimension to {new_cht_final_dim} reflecting directory")
    return new_cht_final_dim
