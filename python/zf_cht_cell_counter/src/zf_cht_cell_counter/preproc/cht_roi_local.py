"""CPU-only ROI-local CHT preprocessing for A/B testing.

This module intentionally does not replace :mod:`cht_patching`.  It writes the
same file names into caller-provided output directories, but builds an
ROI-local rotated canvas directly with OpenCV affine transforms instead of
rotating the full image first.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from skimage.measure import label, regionprops
from skimage.morphology import binary_closing, binary_dilation, disk, remove_small_objects

from zf_cht_cell_counter.preproc.cht_patching import find_img_strides
from zf_cht_cell_counter.training.weight_adj_area import (
    calc_average_cell_diameter,
    compute_pos_weight,
    make_and_save_weights,
)
from zf_cht_cell_counter.utils.file_io import _collect_model_input_paths
from zf_cht_cell_counter.utils.image_io import _load_seg_mask, load_binary_cht, load_image_dynamic, to_uint8_for_pil


def _mkdir(p: Optional[str | os.PathLike]) -> Optional[Path]:
    if p is None:
        return None
    path = Path(p).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _reject_gpu(gpu_enabled) -> None:
    if isinstance(gpu_enabled, str):
        if gpu_enabled.strip().lower() in {"1", "true", "yes", "y", "gpu", "cuda", "auto"}:
            raise ValueError("The ROI-local CHT A/B preprocessing script is CPU-only and does not support GPU acceleration yet. Pass gpu_enabled=False or 'cpu'.")
    elif bool(gpu_enabled):
        raise ValueError("The ROI-local CHT A/B preprocessing script is CPU-only and does not support GPU acceleration yet. Pass gpu_enabled=False or 'cpu'.")


def _round16(x: float) -> int:
    return int(math.ceil(float(x) / 16.0) * 16)


def _iqr_non_outlier_max(values: list[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Cannot size ROI-local preprocessing from an empty image set.")
    q3 = np.percentile(arr, 75)
    q1 = np.percentile(arr, 25)
    iqr = q3 - q1
    non_outliers = arr[arr <= (q3 + (iqr * 1.5))]
    return float(np.max(non_outliers if non_outliers.size else arr))


def _rotated_bbox_dims(width: float, height: float, angle_deg: float) -> tuple[float, float]:
    theta = np.deg2rad(angle_deg)
    rotated_width = abs(width * np.cos(theta)) + abs(height * np.sin(theta))
    rotated_height = abs(width * np.sin(theta)) + abs(height * np.cos(theta))
    return float(rotated_width), float(rotated_height)


def _rotated_component_extent(
    component_mask: np.ndarray,
    angle_deg: float,
    center_x: float,
    center_y: float,
    *,
    use_contour: bool = True,
) -> dict:
    """Estimate post-rotation CHT foreground extent without rotating the full image."""
    mask_u8 = (np.asarray(component_mask) > 0).astype(np.uint8)
    method = "foreground"

    if use_contour:
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            pts = np.concatenate(contours, axis=0).reshape(-1, 2).astype(np.float64)
            method = "contour"
        else:
            ys, xs = np.nonzero(component_mask)
            pts = np.column_stack([xs, ys]).astype(np.float64)
    else:
        ys, xs = np.nonzero(component_mask)
        pts = np.column_stack([xs, ys]).astype(np.float64)

    if pts.size == 0:
        return {
            "width": 0.0,
            "height": 0.0,
            "center_x": float(center_x),
            "center_y": float(center_y),
            "min_x": float(center_x),
            "max_x": float(center_x),
            "min_y": float(center_y),
            "max_y": float(center_y),
            "n_points": 0,
            "method": method,
        }

    M0 = cv2.getRotationMatrix2D((float(center_x), float(center_y)), float(angle_deg), 1.0).astype(np.float64)
    rot_pts = cv2.transform(pts[None, :, :], M0)[0]
    min_x = float(rot_pts[:, 0].min())
    max_x = float(rot_pts[:, 0].max())
    min_y = float(rot_pts[:, 1].min())
    max_y = float(rot_pts[:, 1].max())

    return {
        "width": float(max_x - min_x + 1.0),
        "height": float(max_y - min_y + 1.0),
        "center_x": float((min_x + max_x) / 2.0),
        "center_y": float((min_y + max_y) / 2.0),
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y,
        "n_points": int(pts.shape[0]),
        "method": method,
    }


def _clean_cht_mask(mask_image: np.ndarray, *, cht_min_object_size=None, cht_close_radius=None, cht_dilate_radius=None) -> np.ndarray:
    mask = np.asarray(mask_image) > 0
    if cht_min_object_size is not None:
        mask = remove_small_objects(mask, min_size=int(cht_min_object_size))
    if cht_close_radius is not None and int(cht_close_radius) > 0:
        mask = binary_closing(mask, footprint=disk(int(cht_close_radius)))
    if cht_dilate_radius is not None and int(cht_dilate_radius) > 0:
        mask = binary_dilation(mask, footprint=disk(int(cht_dilate_radius)))
    return mask



def _as_2d_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if arr.dtype != np.uint8:
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return arr

_FISH_CENTROID_LEGACY_SIGMA_PX = 2.0
_FISH_CENTROID_HOLE_AREA = 100
_FISH_CENTROID_MIN_OBJECT_AREA = 20

def _validate_fish_centroid_method(method: str) -> None:
    if method != "cv2_legacy_like":
        raise ValueError(
            "The ROI-local OpenCV pathway now supports only "
            "fish_centroid_method='cv2_legacy_like'; speed is controlled with "
            "fish_centroid_downsample (0 < value <= 1)."
        )

def _scaled_area_threshold(area: int, scale_x: float, scale_y: float) -> int:
    return max(1, int(round(float(area) * float(scale_x) * float(scale_y))))

def _gaussian_kernel_size(sigma: float) -> int:
    radius = int(math.ceil(4.0 * float(sigma)))
    return max(3, (2 * radius) + 1)
  
def _fill_small_holes_cv2(mask: np.ndarray, area_threshold: int) -> np.ndarray:
    """Fill enclosed background components smaller than ``area_threshold``."""
    fg = np.asarray(mask, dtype=bool)
    if fg.size == 0:
        return fg.copy()
    bg = (~fg).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    if num_labels <= 1:
        return fg.copy()
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    out = fg.copy()
    for label_idx in range(1, num_labels):
        if label_idx in border_labels:
            continue
        if int(stats[label_idx, cv2.CC_STAT_AREA]) < int(area_threshold):
            out[labels == label_idx] = True
    return out

def _remove_small_objects_cv2(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Remove foreground components smaller than ``min_area`` using 4-connectivity."""
    fg = np.asarray(mask, dtype=bool)
    if fg.size == 0:
        return fg.copy()
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=4)
    out = np.zeros_like(fg, dtype=bool)
    for label_idx in range(1, num_labels):
        if int(stats[label_idx, cv2.CC_STAT_AREA]) >= int(min_area):
            out[labels == label_idx] = True
    return out

def _fish_centroid_cv2_legacy_like(
    cht_np: np.ndarray,
    *,
    downsample: float = 0.5,
    return_metadata: bool = False,
) -> tuple[float, float, bool] | tuple[float, float, bool, dict]:
    """Estimate fish centroid with OpenCV operations matching legacy semantics."""
    ds = float(downsample)
    if not (0.0 < ds <= 1.0):
        raise ValueError("fish_centroid_downsample must satisfy 0 < value <= 1.")
    img_u8 = _as_2d_uint8(cht_np)
    orig_h, orig_w = img_u8.shape[:2]
    resized_w = max(1, int(round(orig_w * ds)))
    resized_h = max(1, int(round(orig_h * ds)))
    if resized_w > orig_w or resized_h > orig_h:
        resized_w, resized_h = orig_w, orig_h
    if resized_w != orig_w or resized_h != orig_h:
        work_u8 = cv2.resize(img_u8, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    else:
        work_u8 = img_u8
    scale_x = float(resized_w) / float(orig_w)
    scale_y = float(resized_h) / float(orig_h)
    sigma_x = _FISH_CENTROID_LEGACY_SIGMA_PX * scale_x
    sigma_y = _FISH_CENTROID_LEGACY_SIGMA_PX * scale_y
    kx = _gaussian_kernel_size(sigma_x)
    ky = _gaussian_kernel_size(sigma_y)
    work_float = work_u8.astype(np.float32) / 255.0
    blurred = cv2.GaussianBlur(
        work_float,
        (kx, ky),
        sigmaX=sigma_x,
        sigmaY=sigma_y,
        borderType=cv2.BORDER_REPLICATE,
    )
    blurred_u8 = np.clip(np.rint(blurred * 255.0), 0, 255).astype(np.uint8)
    _, bw_u8 = cv2.threshold(blurred_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hole_area = _scaled_area_threshold(_FISH_CENTROID_HOLE_AREA, scale_x, scale_y)
    min_object_area = _scaled_area_threshold(_FISH_CENTROID_MIN_OBJECT_AREA, scale_x, scale_y)
    cleaned = _remove_small_objects_cv2(_fill_small_holes_cv2(bw_u8 > 0, hole_area), min_object_area)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned.astype(np.uint8), connectivity=8)
    fish_found = num_labels > 1
    if fish_found:
        areas = stats[1:, cv2.CC_STAT_AREA]
        label_idx = 1 + int(np.argmax(areas))
        x_small, y_small = centroids[label_idx]
        x_fish = float(x_small) / scale_x
        y_fish = float(y_small) / scale_y
    else:
        y_fish = float(orig_h) / 2.0
        x_fish = float(orig_w) / 2.0
    meta = {
        "fish_centroid_downsample_requested": ds,
        "fish_centroid_scale_x": scale_x,
        "fish_centroid_scale_y": scale_y,
        "fish_centroid_sigma_x": sigma_x,
        "fish_centroid_sigma_y": sigma_y,
        "fish_centroid_hole_area_scaled": int(hole_area),
        "fish_centroid_min_object_area_scaled": int(min_object_area),
    }
    if return_metadata:
        return y_fish, x_fish, bool(fish_found), meta
    return y_fish, x_fish, bool(fish_found)

def _largest_cht_component_cv2(mask_for_regions: np.ndarray) -> Optional[dict]:
    """
    Return largest CHT component geometry using OpenCV connected components.

    Returns area, bbox=(minr, minc, maxr, maxc), centroid=(y, x), and a binary
    component mask for the largest component.
    """
    mask_u8 = (np.asarray(mask_for_regions) > 0).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = 1 + int(np.argmax(areas))
    x = int(stats[largest_label, cv2.CC_STAT_LEFT])
    y = int(stats[largest_label, cv2.CC_STAT_TOP])
    w = int(stats[largest_label, cv2.CC_STAT_WIDTH])
    h = int(stats[largest_label, cv2.CC_STAT_HEIGHT])
    cx, cy = centroids[largest_label]
    return {
        "area": int(stats[largest_label, cv2.CC_STAT_AREA]),
        "bbox": (y, x, y + h, x + w),
        "centroid": (float(cy), float(cx)),
        "component_mask": labels == largest_label,
    }


def _component_orientation_pca(component_mask: np.ndarray) -> float:
    """
    Estimate a skimage-like major-axis orientation for one CHT component.

    The returned radians are normalized to [-pi/2, pi/2] for compatibility with
    the existing rotation-angle decision used by the baseline script.
    """
    ys, xs = np.nonzero(component_mask)
    if xs.size < 2:
        return 0.0
    coords = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    coords -= coords.mean(axis=0, keepdims=True)
    cov = np.cov(coords, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    vx, vy = eigvecs[:, int(np.argmax(eigvals))]
    angle_x = math.atan2(vy, vx)
    orientation = (math.pi / 2.0) - angle_x
    while orientation < -math.pi / 2.0:
        orientation += math.pi
    while orientation > math.pi / 2.0:
        orientation -= math.pi
    return float(orientation)


def _component_orientation_skimage(component_mask: np.ndarray) -> Optional[float]:
    regions = regionprops(label(component_mask))
    if not regions:
        return None
    return float(max(regions, key=lambda r: r.area).orientation)


def _measure_geometry(
    img_path: Path,
    *,
    nd2_rgb_index=None,
    cht_nd2_chan=None,
    cht_rgb_to_grey=None,
    cht_min_object_size=None,
    cht_close_radius=None,
    cht_dilate_radius=None,
    fish_centroid_downsample: float = 0.50,
    fish_centroid_blur_ksize: int = 5,
    fish_centroid_close_radius: int = 2,
    fish_centroid_min_area: int = 20,
    fish_centroid_method: str = "cv2_legacy_like",
    cht_orientation_method: str = "pca",
    validate_orientation_against_skimage: bool = False,
    canonicalize_long_axis_horizontal: bool = False,
) -> Optional[dict]:
    root_name = img_path.stem
    img_base = str(img_path.with_suffix(""))
    mask_image, cht_mask_path = load_binary_cht(img_base=img_base, dtype=np.uint8, add_channel_dim=False)
    if mask_image is None:
        print(f"No CHT image found for root: {root_name}")
        return None

    component0 = time.perf_counter()
    mask_for_regions = _clean_cht_mask(mask_image, cht_min_object_size=cht_min_object_size, cht_close_radius=cht_close_radius, cht_dilate_radius=cht_dilate_radius)
    cht_component = _largest_cht_component_cv2(mask_for_regions)
    cht_component_seconds = time.perf_counter() - component0    
    if cht_component is None:
        return None

    cht_np, _ = load_image_dynamic(path=str(img_path), nd2_rgb_index=nd2_rgb_index, dtype=np.uint8, prefer_norm_npy=False, nd2_channel=cht_nd2_chan, rgb_to_grey=cht_rgb_to_grey, squeeze=True)
    _validate_fish_centroid_method(fish_centroid_method)
    fish0 = time.perf_counter()
    y_fish, x_fish, fish_found, fish_meta = _fish_centroid_cv2_legacy_like(
        cht_np,
        downsample=fish_centroid_downsample,
        return_metadata=True,
    )
    fish_centroid_seconds = time.perf_counter() - fish0

    orientation0 = time.perf_counter()
    component_mask = cht_component["component_mask"]
    pca_orientation = _component_orientation_pca(component_mask)
    skimage_orientation = None
    if cht_orientation_method == "pca":
        mask_orientation = pca_orientation
    elif cht_orientation_method == "skimage_regionprops":
        skimage_orientation = _component_orientation_skimage(component_mask)
        mask_orientation = pca_orientation if skimage_orientation is None else skimage_orientation
    else:
        raise ValueError("cht_orientation_method must be 'pca' or 'skimage_regionprops'.")

    if validate_orientation_against_skimage and skimage_orientation is None:
        skimage_orientation = _component_orientation_skimage(component_mask)

    orientation_validation = {}
    if validate_orientation_against_skimage and skimage_orientation is not None:
        pca_deg = float(np.degrees(pca_orientation))
        skimage_deg = float(np.degrees(skimage_orientation))
        diff = abs(pca_deg - skimage_deg)
        diff = min(diff, abs(diff - 180.0))
        orientation_validation = {
            "skimage_orientation_deg": skimage_deg,
            "pca_orientation_deg": pca_deg,
            "orientation_abs_diff_deg": float(diff),
        }

    minr, minc, maxr, maxc = cht_component["bbox"]
    y_mask, x_mask = cht_component["centroid"]
    delta_centroid_y = y_mask - y_fish
    if delta_centroid_y >= 0:
        rot_angle = 90 - np.degrees(mask_orientation)
    else:
        rot_angle = 270 - np.degrees(mask_orientation)

    width = maxc - minc
    height = maxr - minr
    component_mask = cht_component["component_mask"]
    extent0 = _rotated_component_extent(component_mask, rot_angle, x_mask, y_mask, use_contour=True)
    canonicalized_long_axis_horizontal = False
    if canonicalize_long_axis_horizontal and extent0["height"] > extent0["width"]:
        rot_angle = (rot_angle + 90.0) % 360.0
        canonicalized_long_axis_horizontal = True

    extent = _rotated_component_extent(component_mask, rot_angle, x_mask, y_mask, use_contour=True)
    rotated_width = float(extent["width"])
    rotated_height = float(extent["height"])
    rotated_long_dim = rotated_width
    rotated_short_dim = rotated_height
    bbox_formula_rotated_width, bbox_formula_rotated_height = _rotated_bbox_dims(width, height, rot_angle)
    orientation_extent_seconds = time.perf_counter() - orientation0    
    return {
        "root_name": root_name, "img_path": str(img_path), "cht_mask_path": str(cht_mask_path),
        "orig_height": int(mask_image.shape[0]), "orig_width": int(mask_image.shape[1]),
        "x_mask": float(x_mask), "y_mask": float(y_mask), "rot_angle": float(rot_angle),
        "bbox_width": int(width), "bbox_height": int(height),
        "bbox_minr": int(minr), "bbox_minc": int(minc), "bbox_maxr": int(maxr), "bbox_maxc": int(maxc),
        "rotated_width": float(rotated_width), "rotated_height": float(rotated_height),
        "rotated_long_dim": float(rotated_long_dim), "rotated_short_dim": float(rotated_short_dim),
        "rotated_extent_center_x": float(extent["center_x"]), "rotated_extent_center_y": float(extent["center_y"]),
        "extent_method": extent["method"], "extent_n_points": int(extent["n_points"]),
        "canonicalized_long_axis_horizontal": bool(canonicalized_long_axis_horizontal),
        "bbox_formula_rotated_width": float(bbox_formula_rotated_width),
        "bbox_formula_rotated_height": float(bbox_formula_rotated_height),
        "fish_centroid_method": fish_centroid_method, "fish_found": bool(fish_found),
        "fish_centroid_x": float(x_fish), "fish_centroid_y": float(y_fish),
        "fish_centroid_seconds": float(fish_centroid_seconds),
        "cht_component_seconds": float(cht_component_seconds),
        "orientation_extent_seconds": float(orientation_extent_seconds),
        **fish_meta,        
        "cht_component_method": "cv2_connected_components",
        "cht_component_area": int(cht_component["area"]),
        "cht_orientation_method": cht_orientation_method,
        "orientation_deg": float(np.degrees(mask_orientation)),
        **orientation_validation,
    }

def _affine_for_roi(
    rot_angle: float,
    rotation_center_x: float,
    rotation_center_y: float,
    roi_width: int,
    roi_height: int,
    *,
    rotated_extent_center_x: float,
    rotated_extent_center_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    M = cv2.getRotationMatrix2D(
        (float(rotation_center_x), float(rotation_center_y)),
        float(rot_angle),
        1.0,
    ).astype(np.float64)
    M[0, 2] += (float(roi_width) / 2.0) - float(rotated_extent_center_x)
    M[1, 2] += (float(roi_height) / 2.0) - float(rotated_extent_center_y)
    H = np.vstack([M, [0.0, 0.0, 1.0]])
    inv = np.linalg.inv(H)[:2, :]
    return M, inv

def _max_foreground_box_center_cv2(
    mask_image: np.ndarray,
    box_height: int,
    box_width: int,
    min_fg_fraction: float = 0.10,
    return_score: bool = False,
):
    """Find the fixed-size window center capturing the most foreground."""
    bw_orig = np.asarray(mask_image) > 0
    fg_area = int(np.count_nonzero(bw_orig))
    if fg_area == 0:
        raise ValueError("mask_image is empty; no foreground pixels found")
    min_size = max(1, int(math.ceil(float(min_fg_fraction) * float(fg_area))))
    bw = _remove_small_objects_cv2(bw_orig, min_size)
    if int(np.count_nonzero(bw)) == 0:
        bw = bw_orig
    h, w = bw.shape
    bh = int(min(box_height, h))
    bwid = int(min(box_width, w))
    if bh <= 0 or bwid <= 0:
        raise ValueError(f"Invalid box size ({box_height}, {box_width}) for mask shape {bw.shape}")
    ii = np.pad(bw.astype(np.int32), ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    scores = ii[bh:, bwid:] - ii[:-bh, bwid:] - ii[bh:, :-bwid] + ii[:-bh, :-bwid]
    best_flat = int(np.argmax(scores))
    best_minr, best_minc = np.unravel_index(best_flat, scores.shape)
    best_sum = int(scores[best_minr, best_minc])
    center_r = float(best_minr) + (float(bh) / 2.0)
    center_c = float(best_minc) + (float(bwid) / 2.0)
    if return_score:
        return center_r, center_c, best_sum
    return center_r, center_c


def _affine_for_max_foreground_local_roi(
    complete_mask: np.ndarray,
    rot_angle: float,
    rotation_center_x: float,
    rotation_center_y: float,
    roi_width: int,
    roi_height: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rotate a tight local CHT crop and center the ROI on the max-foreground box."""
    full_mask = np.asarray(complete_mask) > 0
    ys, xs = np.nonzero(full_mask)
    if xs.size == 0:
        M, Minv = _affine_for_roi(
            rot_angle,
            rotation_center_x,
            rotation_center_y,
            roi_width,
            roi_height,
            rotated_extent_center_x=rotation_center_x,
            rotated_extent_center_y=rotation_center_y,
        )
        return M, Minv, {"local_center_found": False, "local_foreground_score": 0}
    min_x, max_x = int(xs.min()), int(xs.max()) + 1
    min_y, max_y = int(ys.min()), int(ys.max()) + 1
    local = full_mask[min_y:max_y, min_x:max_x].astype(np.uint8)
    local_cx = float(rotation_center_x) - float(min_x)
    local_cy = float(rotation_center_y) - float(min_y)
    h, w = local.shape
    R = cv2.getRotationMatrix2D((local_cx, local_cy), float(rot_angle), 1.0).astype(np.float64)
    corners = np.array([[[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]], dtype=np.float64)
    rot_corners = cv2.transform(corners, R)[0]
    min_rx, min_ry = rot_corners[:, 0].min(), rot_corners[:, 1].min()
    max_rx, max_ry = rot_corners[:, 0].max(), rot_corners[:, 1].max()
    canvas_w = max(int(math.ceil(max_rx - min_rx)), int(roi_width), 1)
    canvas_h = max(int(math.ceil(max_ry - min_ry)), int(roi_height), 1)
    tx = -float(min_rx) + max(0.0, (float(canvas_w) - float(max_rx - min_rx)) / 2.0)
    ty = -float(min_ry) + max(0.0, (float(canvas_h) - float(max_ry - min_ry)) / 2.0)
    R_canvas = R.copy()
    R_canvas[0, 2] += tx
    R_canvas[1, 2] += ty
    local_rot = cv2.warpAffine(local, R_canvas, dsize=(canvas_w, canvas_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    center_y, center_x, score = _max_foreground_box_center_cv2(local_rot > 0, roi_height, roi_width, return_score=True)
    C = np.array([[1.0, 0.0, -float(min_x)], [0.0, 1.0, -float(min_y)], [0.0, 0.0, 1.0]])
    R3 = np.vstack([R_canvas, [0.0, 0.0, 1.0]])
    T_roi = np.array([[1.0, 0.0, (float(roi_width) / 2.0) - center_x], [0.0, 1.0, (float(roi_height) / 2.0) - center_y], [0.0, 0.0, 1.0]])
    H = T_roi @ R3 @ C
    M = H[:2, :].astype(np.float64)
    Minv = np.linalg.inv(H)[:2, :].astype(np.float64)
    info = {
        "local_center_found": True,
        "local_crop_min_x": min_x,
        "local_crop_min_y": min_y,
        "local_crop_width": int(w),
        "local_crop_height": int(h),
        "local_rotated_canvas_width": int(canvas_w),
        "local_rotated_canvas_height": int(canvas_h),
        "local_selected_center_x": float(center_x),
        "local_selected_center_y": float(center_y),
        "local_foreground_score": int(score),
    }
    return M, Minv, info

def _save_png(path: Path, arr: np.ndarray, mode: Optional[str] = None) -> None:
    Image.fromarray(to_uint8_for_pil(arr), mode=mode).save(path)


def _new_weight_stats(weight_scope: str) -> dict:
    return {
        "weight_scope": weight_scope,
        "positive_pixels_total": 0,
        "negative_pixels_total": 0,
        "diameter_sum": 0.0,
        "diameter_count": 0,
        "chosen_weight": 0.0,
        "avg_diam": 0.0,
        "stats_accumulated_during_patch_creation": True,
    }


def _accumulate_patch_weight_stats(patch_seg: np.ndarray, weight_stats: dict) -> None:
    pos = int(np.count_nonzero(patch_seg > 0))
    neg = int(patch_seg.size - pos)
    weight_stats["positive_pixels_total"] += pos
    weight_stats["negative_pixels_total"] += neg

    labels = np.unique(patch_seg)
    labels = labels[labels != 0]
    for lab in labels:
        area = int(np.count_nonzero(patch_seg == lab))
        if area > 0:
            equiv_diameter = 2.0 * np.sqrt(float(area) / np.pi)
            weight_stats["diameter_sum"] += float(equiv_diameter)
            weight_stats["diameter_count"] += 1


def _finalize_weight_stats(weight_stats: dict) -> dict:
    positive = int(weight_stats["positive_pixels_total"])
    negative = int(weight_stats["negative_pixels_total"])
    diameter_count = int(weight_stats["diameter_count"])
    weight_stats["chosen_weight"] = float(negative / max(positive, 1))
    weight_stats["avg_diam"] = float(weight_stats["diameter_sum"] / max(diameter_count, 1))
    return weight_stats


def _write_patches(img_roi, cht_mask_roi, hspc_seg_roi, root_name: str, patch_dir: Path, stride_pairs, patch_height: int, output_mode: str, weight_stats: Optional[dict] = None) -> list[dict]:
    patches = []
    for idx, (x0, x1) in enumerate(stride_pairs):
        patch_name = f"{root_name}_p{idx:02d}"
        patch_img = img_roi[:, x0:x1] if img_roi.ndim == 2 else img_roi[:, x0:x1, :]
        patch_mask = cht_mask_roi[:, x0:x1]
        if x1 - x0 < patch_height:
            dc = patch_height - (x1 - x0)
            patch_img = np.pad(patch_img, ((0, 0), (0, dc)) if patch_img.ndim == 2 else ((0, 0), (0, dc), (0, 0)), mode="constant")
            patch_mask = np.pad(patch_mask, ((0, 0), (0, dc)), mode="constant")
        if output_mode == "png":
            _save_png(patch_dir / f"{patch_name}.png", patch_img)
            _save_png(patch_dir / f"{patch_name}_mask.png", patch_mask, mode="L")
        else:
            np.save(patch_dir / f"{patch_name}.npy", patch_img, allow_pickle=False)
            np.save(patch_dir / f"{patch_name}_mask.npy", patch_mask, allow_pickle=False)
        patch_seg = None
        if hspc_seg_roi is not None:
            patch_seg = hspc_seg_roi[:, x0:x1]
            if x1 - x0 < patch_height:
                patch_seg = np.pad(patch_seg, ((0, 0), (0, patch_height - (x1 - x0))), mode="constant")
            assert patch_seg.shape == (patch_height, patch_height)
            if weight_stats is not None:
                _accumulate_patch_weight_stats(patch_seg, weight_stats)
            np.save(patch_dir / f"{patch_name}_seg.npy", patch_seg, allow_pickle=False)
        assert patch_img.shape[:2] == (patch_height, patch_height)
        assert patch_mask.shape == (patch_height, patch_height)
        patches.append({"patch_idx": idx, "patch_name": patch_name, "roi_x0": int(x0), "roi_x1": int(min(x1, img_roi.shape[1])), "roi_y0": 0, "roi_y1": int(patch_height)})
    return patches


def dir_image_proc_cht_roi_local(
    root_dir, 
    cht_train_dir, 
    patch_dir=None, 
    patch_height=None, 
    cht_final_dim=None, 
    create_weight_maps=True, 
    gpu_enabled=False, 
    geometry_margin_px=8, 
    benchmark=False, 
    output_mode="npy", 
    rgb_to_grey="pick_red", 
    cht_rgb_to_grey=None, 
    hspc_rgb_to_grey=None, 
    nd2_rgb_index=None, 
    cht_nd2_chan=None, 
    hspc_nd2_chan=None, 
    cht_min_object_size=None, 
    cht_close_radius=None, 
    cht_dilate_radius=None, 
    fish_centroid_downsample: float = 0.5, 
    fish_centroid_blur_ksize: int = 5, 
    fish_centroid_close_radius: int = 2, 
    fish_centroid_min_area: int = 20, 
    fish_centroid_method: str = "cv2_legacy_like", 
    roi_center_method: str = "max_foreground_local", 
    cht_orientation_method: str = "pca", 
    validate_orientation_against_skimage: bool = False, 
    canonicalize_long_axis_horizontal: bool = False, 
    weight_scope: str = "dataset", 
    weight_stats_mode: str = "accumulate_during_patch_creation", 
    weight_map_memory_mode: str = "no_cache", 
    validate_weight_stats_against_helpers: bool = False
    ):
    """Create ROI-local CHT canvases and patches with baseline-compatible names.

    Intentional differences from the legacy scikit-image pathway remain: OpenCV
    rasterization, direct source-to-ROI affine transforms, no original-size
    rotated image intermediate, no resize=False clipping, local binary-mask
    rotation only for center selection, default half-resolution fish-centroid
    estimation, and the current ROI-local output dimensions/metadata layout.
    """
    _validate_fish_centroid_method(fish_centroid_method)
    if not (0.0 < float(fish_centroid_downsample) <= 1.0):
        raise ValueError("fish_centroid_downsample must satisfy 0 < value <= 1.")
    if roi_center_method not in {"max_foreground_local", "extent_center"}:
        raise ValueError("roi_center_method must be 'max_foreground_local' or 'extent_center'.")
    _reject_gpu(gpu_enabled)
    root_dir = Path(root_dir).expanduser()
    cht_train_dir = _mkdir(cht_train_dir)
    patch_dir = _mkdir(patch_dir)
    if cht_rgb_to_grey is None:
        cht_rgb_to_grey = rgb_to_grey
    if hspc_rgb_to_grey is None:
        hspc_rgb_to_grey = rgb_to_grey
    use_nd2 = nd2_rgb_index is not None and hspc_nd2_chan is not None
    if use_nd2:
        output_mode = "npy"
    if weight_scope != "dataset":
        raise ValueError("Only weight_scope='dataset' is currently implemented for ROI-local preprocessing.")
    if weight_stats_mode != "accumulate_during_patch_creation":
        raise ValueError("Only weight_stats_mode='accumulate_during_patch_creation' is currently implemented.")
    if weight_map_memory_mode != "no_cache":
        raise ValueError("Only weight_map_memory_mode='no_cache' is currently implemented; cache_patch_segs can be added later if needed.")
    weight_stats = _new_weight_stats(weight_scope)

    img_paths = [Path(p) for p in _collect_model_input_paths(root_dir)]
    measurements = {}
    bench_rows = []
    for img_path in img_paths:
        t0 = time.perf_counter()
        m = _measure_geometry(img_path, nd2_rgb_index=nd2_rgb_index, cht_nd2_chan=cht_nd2_chan, cht_rgb_to_grey=cht_rgb_to_grey, cht_min_object_size=cht_min_object_size, cht_close_radius=cht_close_radius, cht_dilate_radius=cht_dilate_radius, fish_centroid_downsample=fish_centroid_downsample, fish_centroid_blur_ksize=fish_centroid_blur_ksize, fish_centroid_close_radius=fish_centroid_close_radius, fish_centroid_min_area=fish_centroid_min_area, fish_centroid_method=fish_centroid_method, cht_orientation_method=cht_orientation_method, validate_orientation_against_skimage=validate_orientation_against_skimage, canonicalize_long_axis_horizontal=canonicalize_long_axis_horizontal)
        if m is not None:
            measurements[m["root_name"]] = m
            m["measurement_seconds"] = time.perf_counter() - t0
    if not measurements:
        raise ValueError(f"No usable CHT masks found in {root_dir}")

    if cht_final_dim is None:
        cht_final_dim = int(math.ceil(_iqr_non_outlier_max([m["rotated_width"] for m in measurements.values()]) + geometry_margin_px))
    if patch_height is None:
        patch_height = _round16(_iqr_non_outlier_max([m["rotated_height"] for m in measurements.values()]) + geometry_margin_px)
    height_rows = sorted(
        [
            (m["root_name"], m["rotated_height"], m.get("bbox_formula_rotated_height"))
            for m in measurements.values()
        ],
        key=lambda x: x[1],
        reverse=True,
    )
    print("Top rotated_height contributors:")
    for row in height_rows[:10]:
        print(row)
    top_patch_height_contributors = [
        {
            "root_name": str(root_name),
            "rotated_height": float(rotated_height),
            "bbox_formula_rotated_height": (None if bbox_height is None else float(bbox_height)),
        }
        for root_name, rotated_height, bbox_height in height_rows[:10]
    ]

    roi_width = int(cht_final_dim)
    roi_height = int(patch_height)
    geometry_warnings = []
    if int(cht_final_dim) < int(patch_height):
        geometry_warnings.append(
            f"cht_final_dim ({int(cht_final_dim)}) is less than patch_height ({int(patch_height)}); "
            "this should only happen with manual overrides or unusual geometry."
        )
    stride_pairs = find_img_strides(img_width=roi_width, patch_height=int(patch_height), min_prop_overlap=0.25) if patch_dir is not None else []

    meta_entries = []
    for img_path in img_paths:
        root_name = img_path.stem
        if root_name not in measurements:
            continue
        total0 = time.perf_counter()
        m = measurements[root_name]
        img_np, _ = load_image_dynamic(path=str(img_path), nd2_rgb_index=nd2_rgb_index, dtype=np.uint8, prefer_norm_npy=False, nd2_channel=(hspc_nd2_chan if use_nd2 else "RGB"), rgb_to_grey=(hspc_rgb_to_grey if use_nd2 else "rgb"), squeeze=True)
        mask_image, _ = load_binary_cht(img_base=str(img_path.with_suffix("")), dtype=np.uint8, add_channel_dim=False)
        seg_path = img_path.with_name(f"{root_name}_seg.npy")
        cell_seg = _load_seg_mask(seg_path) if seg_path.exists() else None
        before_labels = set(np.unique(cell_seg).tolist()) - {0} if cell_seg is not None else set()
        before_cht = int(np.count_nonzero(mask_image))

        center0 = time.perf_counter()
        if roi_center_method == "max_foreground_local":
            M, Minv, center_info = _affine_for_max_foreground_local_roi(
                mask_image > 0,
                m["rot_angle"],
                m["x_mask"],
                m["y_mask"],
                roi_width,
                roi_height,
            )
        else:
            M, Minv = _affine_for_roi(m["rot_angle"], m["x_mask"], m["y_mask"], roi_width, roi_height, rotated_extent_center_x=m["rotated_extent_center_x"], rotated_extent_center_y=m["rotated_extent_center_y"])
            center_info = {
                "local_center_found": False,
                "local_selected_center_x": float(m["rotated_extent_center_x"]),
                "local_selected_center_y": float(m["rotated_extent_center_y"]),
                "local_foreground_score": None,
            }
        local_center_search_seconds = time.perf_counter() - center0
        
        warp0 = time.perf_counter()
        img_roi = cv2.warpAffine(img_np, M, dsize=(roi_width, roi_height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cht_u16 = (mask_image > 0).astype(np.uint16)
        if cell_seg is not None:
            max_label = int(np.max(cell_seg))
            if max_label > np.iinfo(np.uint16).max:
                raise ValueError(f"HSPC label value {max_label} exceeds uint16 range; cannot safely stack CHT and HSPC labels as uint16.")
            label_stack = np.stack([cht_u16, cell_seg.astype(np.uint16, copy=False)], axis=-1)
            label_stack_roi = cv2.warpAffine(label_stack, M, dsize=(roi_width, roi_height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            cht_mask_roi = label_stack_roi[..., 0].astype(np.uint8)
            hspc_seg_roi = label_stack_roi[..., 1].astype(cell_seg.dtype, copy=False)
        else:
            cht_mask_roi = cv2.warpAffine(cht_u16, M, dsize=(roi_width, roi_height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.uint8)
            hspc_seg_roi = None
        warp_seconds = time.perf_counter() - warp0
        assert img_roi.shape[0] == int(patch_height)
        assert img_roi.shape[1] == int(cht_final_dim)
        assert cht_mask_roi.shape == (int(patch_height), int(cht_final_dim))
        if hspc_seg_roi is not None:
            assert hspc_seg_roi.shape == (int(patch_height), int(cht_final_dim))

        if output_mode == "png":
            _save_png(cht_train_dir / f"{root_name}.png", img_roi)
            _save_png(cht_train_dir / f"{root_name}_mask.png", cht_mask_roi, mode="L")
        else:
            np.save(cht_train_dir / f"{root_name}.npy", img_roi, allow_pickle=False)
            np.save(cht_train_dir / f"{root_name}_mask.npy", cht_mask_roi, allow_pickle=False)
        if hspc_seg_roi is not None:
            np.save(cht_train_dir / f"{root_name}_seg.npy", hspc_seg_roi, allow_pickle=False)

        patch0 = time.perf_counter()
        patches = _write_patches(img_roi, cht_mask_roi, hspc_seg_roi, root_name, patch_dir, stride_pairs, int(patch_height), output_mode, weight_stats=weight_stats) if patch_dir is not None else []
        patch_seconds = time.perf_counter() - patch0
        after_labels = set(np.unique(hspc_seg_roi).tolist()) - {0} if hspc_seg_roi is not None else set()
        missing = sorted(before_labels - after_labels)
        ys_roi, xs_roi = np.where(cht_mask_roi > 0)
        if len(xs_roi) > 0:
            post_affine_cht_width = int(xs_roi.max() - xs_roi.min() + 1)
            post_affine_cht_height = int(ys_roi.max() - ys_roi.min() + 1)
            post_affine_long_axis_horizontal = bool(post_affine_cht_width >= post_affine_cht_height)
        else:
            post_affine_cht_width = 0
            post_affine_cht_height = 0
            post_affine_long_axis_horizontal = False
        validation_warnings = []
        if not post_affine_long_axis_horizontal:
            validation_warnings.append("Post-affine CHT bbox is taller than wide; check orientation convention if this is frequent.")
        validation = {
            "n_labels_before": len(before_labels), "n_labels_after": len(after_labels), "label_values_preserved": len(missing) == 0,
            "n_hspc_labels_before": len(before_labels), "n_hspc_labels_after": len(after_labels), "hspc_missing_label_count": len(missing), "hspc_label_values_preserved": len(missing) == 0,
            "cht_foreground_fraction_retained": float(np.count_nonzero(cht_mask_roi) / max(before_cht, 1)), "patch_count": len(patches),
            "post_affine_cht_width": post_affine_cht_width, "post_affine_cht_height": post_affine_cht_height,
            "post_affine_long_axis_horizontal": post_affine_long_axis_horizontal, "warnings": validation_warnings,
        }
        meta_entries.append({"root_name": root_name, "source_image_path": str(img_path), "source_mask_path": m["cht_mask_path"], "orig_height": m["orig_height"], "orig_width": m["orig_width"], "roi_height": roi_height, "roi_width": roi_width, "cht_final_dim": int(cht_final_dim), "patch_height": int(patch_height), "rot_angle_deg": float(m["rot_angle"]), "rotated_width": m.get("rotated_width"), "rotated_height": m.get("rotated_height"), "rotated_long_dim": m.get("rotated_long_dim"), "rotated_short_dim": m.get("rotated_short_dim"), "rotated_extent_center_x": m.get("rotated_extent_center_x"), "rotated_extent_center_y": m.get("rotated_extent_center_y"), "extent_method": m.get("extent_method"), "extent_n_points": m.get("extent_n_points"), "canonicalized_long_axis_horizontal": m.get("canonicalized_long_axis_horizontal"), "bbox_formula_rotated_width": m.get("bbox_formula_rotated_width"), "bbox_formula_rotated_height": m.get("bbox_formula_rotated_height"), "rotation_center_x": float(m["x_mask"]), "rotation_center_y": float(m["y_mask"]), "roi_center_method": roi_center_method, **center_info, "M_src_to_roi": M.tolist(), "M_roi_to_src": Minv.tolist(), "fish_centroid_method": m.get("fish_centroid_method"), "fish_centroid_downsample_requested": m.get("fish_centroid_downsample_requested"), "fish_centroid_scale_x": m.get("fish_centroid_scale_x"), "fish_centroid_scale_y": m.get("fish_centroid_scale_y"), "fish_centroid_sigma_x": m.get("fish_centroid_sigma_x"), "fish_centroid_sigma_y": m.get("fish_centroid_sigma_y"), "fish_centroid_hole_area_scaled": m.get("fish_centroid_hole_area_scaled"), "fish_centroid_min_object_area_scaled": m.get("fish_centroid_min_object_area_scaled"), "fish_centroid_x": m.get("fish_centroid_x"), "fish_centroid_y": m.get("fish_centroid_y"), "fish_found": bool(m.get("fish_found", False)), "cht_component_method": m.get("cht_component_method"), "cht_orientation_method": m.get("cht_orientation_method"), "orientation_deg": m.get("orientation_deg"), "skimage_orientation_deg": m.get("skimage_orientation_deg"), "pca_orientation_deg": m.get("pca_orientation_deg"), "orientation_abs_diff_deg": m.get("orientation_abs_diff_deg"), "patches": patches, "validation": validation})
        if benchmark:
            bench_rows.append({"root_name": root_name, "fish_centroid_seconds": float(m.get("fish_centroid_seconds", 0.0)), "cht_component_seconds": float(m.get("cht_component_seconds", 0.0)), "orientation_extent_seconds": float(m.get("orientation_extent_seconds", 0.0)), "measurement_seconds": float(m.get("measurement_seconds", 0.0)), "measurement_pass_seconds": float(m.get("measurement_seconds", 0.0)), "local_center_search_seconds": local_center_search_seconds, "roi_affine_warp_seconds": warp_seconds, "patch_generation_seconds": patch_seconds, "patch_weight_writing_seconds": 0.0, "total_image_seconds": time.perf_counter() - total0})
    weight_stats = _finalize_weight_stats(weight_stats)
    weight_validation = None
    if validate_weight_stats_against_helpers and patch_dir is not None:
        old_weight = compute_pos_weight(dir=str(patch_dir), mask_type="hspc", mask_suffix="_seg.npy", weight_mode="raw_ratio", device="cpu")
        old_avg_diam, _ = calc_average_cell_diameter(str(patch_dir), cell_ext="_seg.npy")
        old_weight_float = float(old_weight.detach().cpu().numpy().squeeze())
        old_avg_diam_float = float(old_avg_diam)
        weight_validation = {
            "old_compute_pos_weight": old_weight_float,
            "new_accumulated_pos_weight": float(weight_stats["chosen_weight"]),
            "pos_weight_abs_diff": float(abs(old_weight_float - weight_stats["chosen_weight"])),
            "old_avg_diam": old_avg_diam_float,
            "new_avg_diam": float(weight_stats["avg_diam"]),
            "avg_diam_abs_diff": float(abs(old_avg_diam_float - weight_stats["avg_diam"])),
        }
    meta = {"schema": "roi_local_cht_preprocessing_v1", "geometry_margin_px": int(geometry_margin_px), "roi_width": roi_width, "roi_height": roi_height, "cht_final_dim": int(cht_final_dim), "patch_height": int(patch_height), "geometry_warnings": geometry_warnings, "top_patch_height_contributors": top_patch_height_contributors, "weight_map_note": "Positive/negative pixel counts and average cell diameter were accumulated during patch creation. Weight maps use dataset-level chosen_weight and avg_diam.", "weight_stats": {k: v for k, v in weight_stats.items() if k != "diameter_sum"}, "weight_validation": weight_validation, "images": meta_entries}
    parent = cht_train_dir.parent
    with open(parent / "roi_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if create_weight_maps and patch_dir is not None:
        make_and_save_weights(str(patch_dir), sigma=weight_stats["avg_diam"], maximum=weight_stats["chosen_weight"], print_img=False, cell_ext="_seg.npy", new_ext="_weight.npy")
    if benchmark:
        with open(parent / "roi_benchmark.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["root_name", "fish_centroid_seconds", "cht_component_seconds", "orientation_extent_seconds", "measurement_seconds", "measurement_pass_seconds", "local_center_search_seconds", "roi_affine_warp_seconds", "patch_generation_seconds", "patch_weight_writing_seconds", "total_image_seconds"])
            writer.writeheader(); writer.writerows(bench_rows)
    return int(patch_height), int(cht_final_dim), meta
