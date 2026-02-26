#!/usr/bin/env python3
"""
Compute image-level + ROI-level "detectability" metrics for fluorescence images
with torch-em style instance labels (0=background, 1..N instances).

Outputs:
  - image_metrics.csv: one row per image
  - roi_metrics.csv: one row per ROI
"""

from __future__ import annotations
from a01_install_comp_ds import  get_metrics_loader_for_lm

from typing import Dict, List, Tuple, Optional, Union
import os
import math
import numpy as np
import pandas as pd

from dataclasses import dataclass
from collections import defaultdict
from scipy.ndimage import gaussian_filter, sobel
from scipy.spatial import cKDTree
from skimage.morphology import disk, dilation, erosion


# ----------------------------
# Robust helpers
# ----------------------------
def robust_mad(x: np.ndarray, *, scale: float = 1.4826, eps: float = 1e-12) -> float:
    """Median absolute deviation, scaled to be ~sigma for normal data."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return float(scale * mad + eps)


def quantiles(x: np.ndarray, qs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)) -> Dict[str, float]:
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {f"p{int(q*100):02d}": np.nan for q in qs}
    vals = np.quantile(x, qs)
    return {f"p{int(q*100):02d}": float(v) for q, v in zip(qs, vals)}


def equiv_diameter_from_area(area_px: int) -> float:
    """Equivalent diameter in pixels: diameter of a circle with same area."""
    return float(2.0 * math.sqrt(area_px / math.pi)) if area_px > 0 else np.nan


def band_radii_from_deq(deq_px: float, rmin_band=1, rmax_band=6, rmin_outer=1, rmax_outer=10) -> Tuple[int, int]:
    """
    Per-ROI scaling for ring sizes (in px), based on equivalent diameter.
    Tuned for tiny blobs (2-3 px) up to larger cells.
    """
    if not np.isfinite(deq_px):
        return rmin_band, rmin_outer
    r_band = int(np.clip(np.round(0.10 * deq_px), rmin_band, rmax_band))
    r_outer = int(np.clip(np.round(0.20 * deq_px), rmin_outer, rmax_outer))
    return r_band, r_outer


# ----------------------------
# Boundary definition (robust for tiny ROIs)
# ----------------------------
def boundary_pixels(roi: np.ndarray) -> np.ndarray:
    """
    Return ROI boundary pixels as boolean mask.
    Robust for tiny objects: boundary = ROI pixels that disappear after 1px erosion.
    """
    if roi.dtype != bool:
        roi = roi.astype(bool)
    er = erosion(roi, disk(1))
    return roi & (~er)


def outer_ring(roi: np.ndarray, r_outer: int) -> np.ndarray:
    """Outer ring: dilated ROI minus ROI itself."""
    se = disk(int(max(1, r_outer)))
    dil = dilation(roi, se)
    return dil & (~roi)


# ----------------------------
# Main per-image processing
# ----------------------------
def process_image(
    img: np.ndarray,
    labels: np.ndarray,
    *,
    dataset_id: str,
    image_id: str,
    sigma: float = 0.7,
    eps: float = 1e-8,
    roi_pos_z_thresh: float = 3.0,
) -> Tuple[Dict, List[Dict]]:
    """
    Compute image metrics and per-ROI metrics.

    Parameters
    ----------
    img : 2D numpy array
        Fluorescence image.
    labels : 2D numpy array (int)
        Instance labels (0 background, 1..N).
    """
    if img.ndim != 2:
        raise ValueError(f"img must be 2D, got shape {img.shape}")
    if labels.shape != img.shape:
        raise ValueError(f"labels shape {labels.shape} must match img shape {img.shape}")

    # --- convert image to float
    I = img.astype(np.float32, copy=False)

    # --- OPTIONAL: robust baseline subtraction (helps across datasets)
    # subtract 5th percentile, clamp at 0
    p05 = np.quantile(I[np.isfinite(I)], 0.05) if np.isfinite(I).any() else 0.0
    I0 = I - p05
    I0[I0 < 0] = 0.0

    # --- smooth for gradients
    Is = gaussian_filter(I0, sigma=sigma)

    # --- gradients
    gx = sobel(Is, axis=1)
    gy = sobel(Is, axis=0)
    gmag = np.hypot(gx, gy)

    # masks
    bg_mask = labels == 0
    fg_mask = labels > 0

    # --- image-level histogram-like summaries
    img_q = quantiles(I0)
    bg_q = quantiles(I0[bg_mask]) if np.any(bg_mask) else {k: np.nan for k in img_q}
    fg_q = quantiles(I0[fg_mask]) if np.any(fg_mask) else {k: np.nan for k in img_q}

    # --- image-level background texture (gradients)
    bg_g_median = float(np.median(gmag[bg_mask])) if np.any(bg_mask) else np.nan
    bg_g_mad = robust_mad(gmag[bg_mask]) if np.any(bg_mask) else np.nan

    # prepare ROI ids
    roi_ids = np.unique(labels)
    roi_ids = roi_ids[roi_ids != 0]

    # --- centroid extraction (simple, fast) for KDTree
    # We'll compute centroids from pixel coordinates.
    centroids = []
    areas = []
    for rid in roi_ids:
        ys, xs = np.where(labels == rid)
        if ys.size == 0:
            centroids.append((np.nan, np.nan))
            areas.append(0)
        else:
            centroids.append((float(xs.mean()), float(ys.mean())))
            areas.append(int(ys.size))

    # KDTree for neighbor distances
    roi_rows: List[Dict] = []
    if len(roi_ids) >= 2:
        tree = cKDTree(np.array(centroids))
        # k includes self at index 0 distance=0
        dists, idxs = tree.query(np.array(centroids), k=min(6, len(roi_ids)))
    else:
        dists, idxs = None, None

    # Per-ROI metrics
    roi_vs_bg_z_list = []

    for i, rid in enumerate(roi_ids):
        roi = labels == rid
        area_px = areas[i]
        deq_px = equiv_diameter_from_area(area_px)
        r_band, r_outer = band_radii_from_deq(deq_px)

        # Boundary (inside) + outer ring (outside)
        bmask = boundary_pixels(roi)  # 1px boundary robust for tiny objects
        omask = outer_ring(roi, r_outer=r_outer)

        # If outer ring is empty (ROI touches edge), fall back to background pixels
        if not np.any(omask):
            omask = bg_mask.copy()

        # intensity stats
        roi_med = float(np.median(I0[roi])) if np.any(roi) else np.nan
        out_med = float(np.median(I0[omask])) if np.any(omask) else np.nan
        out_mad = robust_mad(I0[omask]) if np.any(omask) else np.nan
        roi_vs_bg_z = (roi_med - out_med) / (out_mad + eps) if np.isfinite(out_mad) else np.nan

        # gradient stats
        edge_g = float(np.median(gmag[bmask])) if np.any(bmask) else np.nan
        bg_g = float(np.median(gmag[omask])) if np.any(omask) else np.nan
        bg_g_local_mad = robust_mad(gmag[omask]) if np.any(omask) else np.nan

        S_edge = edge_g / (bg_g + eps) if np.isfinite(edge_g) and np.isfinite(bg_g) else np.nan
        S_gsnr = edge_g / (bg_g_local_mad + eps) if np.isfinite(edge_g) and np.isfinite(bg_g_local_mad) else np.nan

        # optional contrast Z-score using std
        out_std = float(np.std(Is[omask])) if np.any(omask) else np.nan
        mu_roi = float(np.mean(Is[roi])) if np.any(roi) else np.nan
        mu_out = float(np.mean(Is[omask])) if np.any(omask) else np.nan
        S_dI = (mu_roi - mu_out) / (out_std + eps) if np.isfinite(out_std) else np.nan

        # neighbor distances
        nn1 = np.nan
        nn5 = np.nan
        if dists is not None:
            # dists[i][0] = 0 to itself; nearest neighbor is index 1 if exists
            if dists.shape[1] >= 2:
                nn1 = float(dists[i][1])
            # 5th neighbor => index 5 if it exists (self=0)
            if dists.shape[1] >= 6:
                nn5 = float(dists[i][5])

        roi_rows.append(
            dict(
                dataset_id=dataset_id,
                image_id=image_id,
                roi_id=int(rid),
                area_px=int(area_px),
                equiv_diam_px=float(deq_px),
                centroid_x=float(centroids[i][0]),
                centroid_y=float(centroids[i][1]),
                r_band=int(r_band),
                r_outer=int(r_outer),
                nn1_dist_px=nn1,
                nn5_dist_px=nn5,
                roi_med=roi_med,
                outer_med=out_med,
                outer_mad=out_mad,
                roi_vs_bg_z=roi_vs_bg_z,
                edge_g=edge_g,
                bg_g=bg_g,
                bg_g_mad=bg_g_local_mad,
                S_edge=S_edge,
                S_gsnr=S_gsnr,
                S_dI=S_dI,
            )
        )

        roi_vs_bg_z_list.append(roi_vs_bg_z)

    # Image-level ROI-positive fraction
    roi_vs_bg_z_arr = np.array(roi_vs_bg_z_list, dtype=float)
    roi_pos_frac = float(np.mean(roi_vs_bg_z_arr > roi_pos_z_thresh)) if roi_vs_bg_z_arr.size else np.nan

    bg = int(np.count_nonzero(labels == 0))
    fg = int(np.count_nonzero(labels > 0))
    tot = bg + fg 
    if tot > 0 and (bg == 0 or fg == 0):
        print(f"[WARN] {dataset_id} img={image_id}: bg={bg} fg={fg} tot={tot} unique_labels={np.unique(labels)[:10]}")
    
    image_row = dict(
        dataset_id=dataset_id,
        image_id=image_id,
        n_rois=int(len(roi_ids)),
        # image quantiles
        **{f"img_{k}": v for k, v in img_q.items()},
        **{f"bg_{k}": v for k, v in bg_q.items()},
        **{f"roi_{k}": v for k, v in fg_q.items()},
        img_dynamic_range=(img_q["p99"] - img_q["p01"])
            if np.isfinite(img_q["p99"]) and np.isfinite(img_q["p01"]) else np.nan,
        bg_grad_median=bg_g_median,
        bg_grad_mad=bg_g_mad,
        roi_pos_frac_z3=roi_pos_frac,
    
        bg_px=bg,
        fg_px=fg,
        bg_frac=bg / (tot + eps),
        fg_frac=fg / (tot + eps),
        bg_to_fg=bg / (fg + eps),
    )

    return image_row, roi_rows


# ----------------------------
# Script entry: YOU plug in loading
# ----------------------------
def main():
    """
      NEEDED:
      dataset_id (str), image_id (str), img (2D np array), labels (2D int np array)
    """
    image_rows = []
    roi_rows_all = []
    base_path = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/torchem_dataset_download")

    loader = get_metrics_loader_for_lm(
        root=os.path.expanduser(base_path),
        patch_shape=(512, 512),
        split_choice="train",
        n_samples_per_dataset=200,
        batch_size=1,
        num_workers=8,
    )
    
    # per-dataset image index
    ds_counts = defaultdict(int)
    
    for i, batch in enumerate(loader):
        raw, lab, ds_name = batch  # NamedDataset returns 3 items
    
        if isinstance(ds_name, (list, tuple)) and len(ds_name) == 1:
            ds_name = ds_name[0]
        if isinstance(ds_name, (bytes, bytearray)):
            ds_name = ds_name.decode("utf-8")
        ds_name = str(ds_name)
    
        image_id = ds_counts[ds_name]
        ds_counts[ds_name] += 1
        
        ## need to use copy
        arr = raw.detach().cpu().numpy().squeeze(0).copy()   # (CHW) or (HW)
        labels = lab.detach().cpu().numpy().squeeze().copy() # (11HW) -> (HW)
    
        assert labels.ndim == 2, f"labels.ndim should be 2, got {labels.ndim} (shape={labels.shape})"
    
        ## ensure grayscale float32 image
        if arr.ndim == 3 and arr.shape[0] == 3:
            # (C,H,W) -> (H,W,C)
            arr = np.transpose(arr, (1, 2, 0))
    
        if arr.ndim == 3:
            arr = arr[..., :3].astype(np.float32)
            arr = arr @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) ## HW
    
        elif arr.ndim == 2:
            arr = arr.astype(np.float32)
    
        else:
            raise ValueError(f"Unexpected raw ndim={arr.ndim}, shape={arr.shape}")
    
        image_row, roi_rows = process_image(
                                img=arr,
                                labels=labels,
                                dataset_id=ds_name,
                                image_id=image_id
                            )
                            
        image_rows.append(image_row)
        roi_rows_all.extend(roi_rows)
        ## print to confirm it is running == every 50 images
        if (i + 1) % 50 == 0:
            print(
                f"[{i+1}] ds={ds_name} img_id={image_id} "
                f"images={len(image_rows)} rois={len(roi_rows_all)} "
                f"this_img_rois={len(roi_rows)} "
                f"arr={arr.shape} labels_unique={len(np.unique(labels)) - 1}",
                flush=True
            )

    image_df = pd.DataFrame(image_rows)
    roi_df = pd.DataFrame(roi_rows_all)
    image_df.to_csv(os.path.join(base_path, "all_image_metrics_ms.csv"), index=False)
    roi_df.to_csv(os.path.join(base_path, "all_roi_metrics_ms.csv"), index=False)
    print("DONE")
    print("total images:", len(image_rows))
    print("total rois:", len(roi_rows_all))
    print("datasets:", dict(ds_counts))
        
if __name__ == "__main__":
    main()
