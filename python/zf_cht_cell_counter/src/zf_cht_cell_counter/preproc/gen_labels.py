import os
import json
import fnmatch
from pathlib import Path

import numpy as np
import cv2

from zf_cht_cell_counter.utils.image_io import _resolve_image_path
from zf_cht_cell_counter.utils.nd2_io import _first_hw_from_nd2

###---------------------------CREATING MASK PNGS FROM .JSONS-----------------###
# PULLED DIRECTLY FROM THIS REPO:: https://gist.github.com/frakw/bec9e3a4ce5576bdff6721bb0ea204f6

# Author : frakw
# Date : 2023-12-04
# Description : Convert all labelme generated json into mask image in every subdirectory
# Usage : python labelme_gen_mask_img.py

def gen_mask_img(root_dir, json_filename):
    """
    Generate a mask image for a LabelMe .json in the same directory.
    Output: <json_stem>_mask.png (white ROI on black background)
    Supports benchmarking dimensions from .png/.tif/.tiff/.jpg/.jpeg/.nd2
    and removes '_full' from imagePath when resolving.
    """
    with open(json_filename, "r") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        print(f"No CHT processing for {json_filename} (not a LabelMe object JSON)")
        return
  
    # ---- get polygon points safely ----
    shapes = data.get("shapes", [])
    if not shapes or "points" not in shapes[0]:
        print(f"No CHT processing for {json_filename} (no shapes/points)")
        return

    points = np.array(shapes[0]["points"], dtype=np.int32)
    if points.ndim != 2 or points.shape[1] != 2:
        print(f"No CHT processing for {json_filename} (bad point array shape {points.shape})")
        return

    # ---- resolve image path for dimensions ----
    image_path_in_json = data.get("imagePath", "")
    target_dirname = os.path.dirname(json_filename)

    img_path = _resolve_image_path(json_filename, image_path_in_json)
    if img_path is None:
        og_base = Path(os.path.basename(image_path_in_json)).stem
        print(f"No Image Found to Benchmark Dimensions for {og_base} (json={json_filename})")
        return

    ext = Path(img_path).suffix.lower()
    if ext == ".nd2":
        try:
            h, w = _first_hw_from_nd2(img_path)
            image_for_shape = np.zeros((h, w, 3), dtype=np.uint8)
        except Exception as e:
            print(f"Failed reading ND2 for dims: {img_path} ({e})")
            return
    else:
        image_for_shape = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image_for_shape is None:
            print(f"Failed reading image for dims: {img_path}")
            return

    mask = np.zeros_like(image_for_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [points], (255, 255, 255))

    out_stem = Path(json_filename).stem
    mask_img_filename = os.path.join(target_dirname, out_stem + "_mask.png")
    cv2.imwrite(mask_img_filename, mask)
    
def gen_all_labelme(root_dir):
    """
    Creates png image of .json with mask, where (0)=bg and (256)=ROI (white)
    Arguements:
    root_dir (str): Dir where original images and corresponding .jsons are located
    """
    full_root_dir = os.path.expanduser(root_dir)
    for dirname, dirnames, filenames in os.walk(full_root_dir):
        for filename in filenames:
            if fnmatch.fnmatch(filename,"*.json") == True:
                relative_filename = os.path.join(dirname,filename)
                relative_filename = relative_filename.replace("\\","/")
                print("generate mask img for " + relative_filename)
                gen_mask_img(full_root_dir, relative_filename)
            else:
                pass
