from __future__ import annotations

import os
import sys
import json
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg

def to_ais_format(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    # already HW
    if img.ndim == 2:
        return img
    if img.ndim != 3:
        raise ValueError(f"Unsupported shape for micro-sam inference: {img.shape}")
    # CHW single-channel -> HW
    if img.shape[0] == 1:
        return img[0]  # already HW
    if img.shape[0] == 3 and img.shape[-1] != 3:
        return np.transpose(img, (1, 2, 0))  # HWC
    # HWC single-channel -> HW
    if img.shape[-1] == 1:
        return img[..., 0]  # HW
    # HWC RGB -> HWC RGB
    if img.shape[-1] == 3:
        return img
    # Anything else: ambiguous / unsupported for micro-sam automatic 2D
    raise ValueError(
        f"Unsupported 3D shape for micro-sam inference (expected HW, 1xHW, HWx1, 3xHW, HWx3): {img.shape}"
    )
    
## -----------------------creating tiling -------------------------------------
def tile_halo_from_patch(patch_shape):
    p = patch_shape[-1] if isinstance(patch_shape, tuple) else patch_shape  
    tile = int(p * 0.75) 
    halo = int(p * 0.125) 
    return (tile, tile), (halo, halo)


tile_halo_from_patch((1, 512, 512))
