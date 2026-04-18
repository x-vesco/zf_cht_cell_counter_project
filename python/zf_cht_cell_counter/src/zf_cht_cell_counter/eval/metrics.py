import os
import numpy as np
import torch
from PIL import Image
from typing import Optional

from scipy.sparse import csr_matrix
from scipy.optimize import linear_sum_assignment

from torchvision.transforms import Resize, InterpolationMode
from zf_cht_cell_counter.utils.image_io  import _load_seg_mask
from zf_cht_cell_counter.postproc.mask_resize  import gen_original_dimension_mask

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

def _compute_ap_arrays(masks_true, masks_pred, threshold):
    """Internal AP helper that always operates on list inputs."""
    ap = np.zeros((len(masks_true), len(threshold)), np.float32)
    tp = np.zeros((len(masks_true), len(threshold)), np.float32)
    fp = np.zeros((len(masks_true), len(threshold)), np.float32)
    fn = np.zeros((len(masks_true), len(threshold)), np.float32)
    n_true = np.array([len(np.unique(mt)) - 1 for mt in masks_true])
    n_pred = np.array([len(np.unique(mp)) - 1 for mp in masks_pred])

    for n in range(len(masks_true)):
        if n_pred[n] > 0:
            iou = _intersection_over_union(masks_true[n], masks_pred[n])[1:, 1:]
            for k, th in enumerate(threshold):
                tp[n, k] = _true_positive(iou, th)
        fp[n] = n_pred[n] - tp[n]
        fn[n] = n_true[n] - tp[n]
        ap[n] = tp[n] / (tp[n] + fp[n] + fn[n])
    return ap, tp, fp, fn


def average_precision(
    masks_true,
    masks_pred,
    threshold=[0.5, 0.75, 0.9],
    region_mask=None,
    return_subregion_metrics=False,
):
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
        added by this dir::
        subregion_metrics (dict, optional):
            Returned only when ``return_subregion_metrics=True``.
            Includes in/out region AP/TP/FP/FN arrays.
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

    ap, tp, fp, fn = _compute_ap_arrays(masks_true, masks_pred, threshold)

    subregion_metrics = None
    if region_mask is not None:
        if not isinstance(region_mask, list):
            region_mask = [region_mask]
        if len(region_mask) != len(masks_true):
            raise ValueError(
                "metrics.average_precision requires len(region_mask)==len(masks_true)"
            )

        region_in_true, region_in_pred = [], []
        region_out_true, region_out_pred = [], []
        for n in range(len(masks_true)):
            roi = np.asarray(region_mask[n]).squeeze()
            if roi.shape != masks_true[n].shape:
                raise ValueError(
                    f"region_mask shape {roi.shape} must match masks shape {masks_true[n].shape}"
                )
            roi_bool = roi > 0
            out_bool = ~roi_bool

            true_in = np.where(roi_bool, masks_true[n], 0).astype(np.int32, copy=False)
            pred_in = np.where(roi_bool, masks_pred[n], 0).astype(np.int32, copy=False)
            true_out = np.where(out_bool, masks_true[n], 0).astype(np.int32, copy=False)
            pred_out = np.where(out_bool, masks_pred[n], 0).astype(np.int32, copy=False)

            region_in_true.append(true_in)
            region_in_pred.append(pred_in)
            region_out_true.append(true_out)
            region_out_pred.append(pred_out)

        ap_in, tp_in, fp_in, fn_in = _compute_ap_arrays(region_in_true, region_in_pred, threshold)
        ap_out, tp_out, fp_out, fn_out = _compute_ap_arrays(region_out_true, region_out_pred, threshold)
        subregion_metrics = {
            "ap_in_region": ap_in,
            "tp_in_region": tp_in,
            "fp_in_region": fp_in,
            "fn_in_region": fn_in,
            "ap_out_region": ap_out,
            "tp_out_region": tp_out,
            "fp_out_region": fp_out,
            "fn_out_region": fn_out,
        }

    if not_list:
        ap, tp, fp, fn = ap[0], tp[0], fp[0], fn[0]
        if subregion_metrics is not None:
            subregion_metrics = {k: v[0] for k, v in subregion_metrics.items()}

    if return_subregion_metrics:
        return ap, tp, fp, fn, subregion_metrics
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

def _dice_at_threshold(y_logits_1hw: torch.Tensor, 
                        y_true_1hw: torch.Tensor, 
                        thr: float, 
                        device="cuda") -> float:
    """
    Per-image dice where prediction is binarized by sigmoid(logits) >= thr.
    Expects y_logits_1hw and y_true_1hw as (1,H,W) or (H,W).
    """
    y = y_logits_1hw.detach()
    if y.ndim == 3:
        y = y.squeeze(0)
    prob = torch.sigmoid(y)
    pred = (prob >= float(thr)).to(torch.float32)

    t = y_true_1hw.detach()
    if t.ndim == 3:
        t = t.squeeze(0)
    # ensure binary GT
    t = (t > 0).to(torch.float32).to(device)

    inter = torch.sum(pred * t)
    denom = torch.sum(pred) + torch.sum(t)
    return float((2.0 * inter + 1e-7) / (denom + 1e-7))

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

def _to_bin_mask(y_logits: torch.Tensor, thr: float) -> np.ndarray:
    """Convert 1xHxW or HxW logits to uint8 binary mask using sigmoid+thr."""
    prob = torch.sigmoid(y_logits.detach())
    if prob.ndim == 3:
        prob = prob.squeeze(0)
    return (prob >= float(thr)).to(torch.uint8).cpu().numpy()

def compute_detected_cell_percentage(mask, 
                                    image_path: str, 
                                    padding: tuple[int, int, int, int],
                                    threshold: Optional[float] = None,
                                    device="cuda"):
    """
    Computes the % of cells in "_seg.npy" file that meet IoU threshold
    Note: "seg_npy needs to be in same folder as those that created DatSet
    Args:
        mask: (as loaded by dataloader)
        image_path: (str) path of images -- passed thorugh dataloader
        padding(touple of 4 floats): tuple (left, top, right, bottom) for change in image height
    Returns:
    detect_percentage (float): the % of detected cells at threshold for mask
    """
    if threshold is not None:
        pred_mask=_to_bin_mask(y_logits=mask, thr=threshold)
    else:
        pred_mask = mask.cpu().detach().squeeze().numpy()
        pred_mask = (pred_mask > 0).astype(np.uint8)

    path_dir, filename = os.path.split(image_path)
    base, _ = os.path.splitext(filename)  # no original extension
    seg_npy_path = os.path.join(path_dir, f"{base}_seg.npy")
    if not os.path.exists(seg_npy_path):
        print(f"No seg_npy file for {image_path}")
        return None
      
    seg_mask =_load_seg_mask(seg_npy_path)
    ## getting original width and height for shape 
    og_h, og_w = seg_mask.shape
    og_mask = gen_original_dimension_mask(pred_mask=pred_mask, 
                                og_dimensions=(og_w, og_h), 
                                padding=padding,
                                cellprob_threshold = 0.5)
    og_bool = og_mask.astype(bool)                            
                                
    cell_ids = np.unique(seg_mask)
    cell_ids = cell_ids[cell_ids != 0] ## exclude 0
    if cell_ids.size == 0:
        return 0.0

    detected = 0
    for cid in cell_ids:
        rr, cc = np.nonzero(seg_mask == cid)
        if rr.size == 0 or cc.size == 0:
            continue
        # row and column centroid w/ clamping
        r_center = int(np.clip(int(np.round(rr.mean())), 0, og_bool.shape[0] - 1))
        c_center = int(np.clip(int(np.round(cc.mean())), 0, og_bool.shape[1] - 1))
        if og_bool[r_center, c_center]:
            detected += 1

    return detected / float(cell_ids.size)
