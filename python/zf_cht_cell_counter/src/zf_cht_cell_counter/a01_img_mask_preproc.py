import json
import numpy as np
import cv2
import os
import fnmatch
from pathlib import Path
from PIL import Image
import random
from typing import Optional
import shutil
import re

def _require_nd2():
    """Lazy import for nd2. Called if ND2 actually used."""
    try:
        import nd2
    except ImportError as e:
        raise ImportError(
            "ND2 functionality requires the 'nd2' package.\n"
            "Install it via your optional extras, e.g.:\n"
            "    pip install zf_cht_cell_counter[nd2]\n"
            "or\n"
            "    pip install nd2"
        ) from e
    return nd2

###---------------------------CREATING MASK PNGS FROM .JSONS-----------------###
# PULLED DIRECTLY FROM THIS REPO:: https://gist.github.com/frakw/bec9e3a4ce5576bdff6721bb0ea204f6

# Author : frakw
# Date : 2023-12-04
# Description : Convert all labelme generated json into mask image in every subdirectory
# Usage : python labelme_gen_mask_img.py

def _first_hw_from_nd2(nd2_path: str) -> tuple[int, int]:
    """
    Read ND2 and return (H, W) from the first plane.
    """
    _require_nd2()
    arr = nd2.imread(nd2_path)  # shape varies: (T, Z, C, Y, X) or (Z, C, Y, X) etc.
    if arr.ndim < 2:
        raise ValueError(f"Unexpected ND2 array shape: {arr.shape}")
    h, w = arr.shape[-2], arr.shape[-1]
    return int(h), int(w)

def _first_hw_from_nd2(nd2_path: str) -> tuple[int, int]:
    """
    Read ND2 and return (H, W) from the first plane.
    Works with the `nd2` package: pip install nd2
    """
    _require_nd2()
  
    arr = nd2.imread(nd2_path)  # shape varies: (T, Z, C, Y, X) or (Z, C, Y, X) etc.

    # Find the last two dims as Y, X (most common for nd2.imread)
    if arr.ndim < 2:
        raise ValueError(f"Unexpected ND2 array shape: {arr.shape}")

    h, w = arr.shape[-2], arr.shape[-1]
    return int(h), int(w)


def _resolve_image_path(json_filename: str, image_path_in_json: str) -> str | None:
    """
    Resolve the actual image path to use for dimension benchmarking.
    - strips directories from imagePath
    - removes '_full' from basename
    - tries png/tif/tiff/nd2 in the json's directory
    """
    target_dir = os.path.dirname(json_filename)

    # LabelMe often stores just a filename, but sometimes includes a subpath
    base_name = os.path.basename(image_path_in_json)

    stem = Path(base_name).stem
    stem = re.sub(r"_full$", "", stem)  
    stem = stem.replace("_full", "")  

    # If the JSON says an extension, try it too (but with cleaned stem)
    # Try common raster first, then ND2.
    candidates = [
        os.path.join(target_dir, stem + ".png"),
        os.path.join(target_dir, stem + ".tif"),
        os.path.join(target_dir, stem + ".tiff"),
        os.path.join(target_dir, stem + ".jpg"),
        os.path.join(target_dir, stem + ".jpeg"),
        os.path.join(target_dir, stem + ".nd2"),
    ]
    candidates.insert(0, os.path.join(target_dir, base_name))

    for p in candidates:
        if os.path.exists(p):
            return p

    return None


def gen_mask_img(root_dir, json_filename):
    """
    Generate a mask image for a LabelMe .json in the same directory.
    Output: <json_stem>_mask.png (white ROI on black background)
    Supports benchmarking dimensions from .png/.tif/.tiff/.jpg/.jpeg/.nd2
    and removes '_full' from imagePath when resolving.
    """
    with open(json_filename, "r") as f:
        data = json.load(f)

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

###---------------------------TRAIN AND TEST PARTITION-----------------------###

def png_train_test_part(root_dir,
                        new_dir, 
                        perc_test = 0.2, 
                        perc_val = None,
                        max_dim: Optional[int] = None,
                        nd2_chan: Optional[int] = None,
                        ):
    """
    Creates a train and test directory with PNG images for custom dataset, with only
    those with seg_npy files added to test directory
    Returns: directory with two subdirectories (new_dir/train or /test) that have png 
    image, mask, and seg_npy file for each image
    Arguements:
    root_dir (str): Dir where original images are located
    new_dir (str): Dir where new image pairs under /train and /test will be located
    perc_test (float): the percentage of the data that should be test data 
    """
    # Collect unique root names
    all_files = os.listdir(root_dir)
    
    if nd2_chan is not None:
        root_names = list(set(
            f.split(".nd2")[0]
            for f in all_files
            if f.endswith(".nd2")
        ))
    else:
        root_names = list({
            (f[:-len("_mask.png")] if f.lower().endswith("_mask.png") else os.path.splitext(f)[0])
            for f in all_files
            if f.lower().endswith(("_mask.png", ".json", ".tif", ".tiff"))
        })

    hspc_annot_names = []
    hspc_no_annot_names = []
    large_root_names = []
    checked_root_names = []
    for root_name in root_names:
        tif_check = os.path.join(root_dir,root_name+'.tif')
        tiff_check = os.path.join(root_dir,root_name+'.tiff')
        png_check = os.path.join(root_dir,root_name+'.png')
  
        if nd2_chan is not None:
              if os.path.exists(os.path.join(root_dir,root_name+'.nd2')):
                  checked_root_names.append(root_name)
        else:
            if os.path.exists(tif_check):
                fp_check = tif_check
            elif os.path.exists(tiff_check):
                fp_check = tiff_check
            elif os.path.exists(png_check):
                fp_check = png_check
            else:
                print(f"Cannot check image dimensions for {root_name} (no .png/.tif/.tiff found)")
                continue

            image_dim_check = Image.open(fp_check)
            check_w, check_h = image_dim_check.size
            print(f"THE DIMENSIONS {check_w}, {check_h}")
            if isinstance(max_dim, int):
                if check_h <= max_dim and check_w <= max_dim:
                    checked_root_names.append(root_name)
                else:
                    large_root_names.append(root_name)
            else:
                    checked_root_names.append(root_name)


    for checked_name in checked_root_names:
      if os.path.exists(os.path.join(root_dir,checked_name+'_seg.npy')): 
          hspc_annot_names.append(checked_name)
      else:
          hspc_no_annot_names.append(checked_name)
  
    # getting length of each groups 
    len_hspcs_annot = len(hspc_annot_names)
    len_no_hspcs_annot = len(hspc_no_annot_names)

    # shuttle for randomness
    random.shuffle(hspc_annot_names)
    random.shuffle(hspc_no_annot_names)
  
    ## target legnths 
    total_count = len(checked_root_names)
    test_target = round(perc_test * total_count)  # X % of total data
    if test_target == 0 and perc_test > 0:
        test_target = 1
    if perc_val is not None:
        val_target = round(perc_val * total_count) # X % of total data
        if val_target == 0 and perc_val > 0:
            val_target = 1
    else:
        val_target = 0
      
    if len(hspc_annot_names) >= test_target:
        test_roots_hspcs = random.sample(hspc_annot_names, test_target)
        hspc_annot_left = list(set(hspc_annot_names) - set(test_roots_hspcs))
        test_roots_all = test_roots_hspcs
        hspc_no_annot_left = hspc_no_annot_names
    else:
        test_roots_hspcs = hspc_annot_names
        hspc_annot_left = []
        remaining = test_target - len(test_roots_hspcs)
        test_roots_no_hspcs = random.sample(hspc_no_annot_names, remaining)
        hspc_no_annot_left = list(set(hspc_no_annot_names) - set(test_roots_no_hspcs))
        test_roots_all = test_roots_hspcs + test_roots_no_hspcs
    
    ## validation test from "leftovers"
    val_pool = list(set(hspc_annot_left + hspc_no_annot_left))
    random.shuffle(val_pool)
    val_roots_all = random.sample(val_pool, min(val_target, len(val_pool)))
      
    ## if not test sample, will be used as training image
    train_roots_all = list(set(checked_root_names) - set(test_roots_all) - set(val_roots_all)) 
    
    print(f"Test set: {len(test_roots_all)} with {len(test_roots_hspcs)} HSPC annotations")
    print(f"Validation set: {len(val_roots_all)}")
    print(f"Train set: {len(train_roots_all)}")
    print(f"Large image set: {len(large_root_names)}")
    
    ## creating train and test directories
    train_dir = os.path.join(new_dir,"train")
    test_dir = os.path.join(new_dir,"test")
    val_dir = os.path.join(new_dir, "validation")
    large_dir = os.path.join(new_dir, "large_imgs")
  
    ## create directory if doesn't exist 
    if not os.path.exists(train_dir):
        os.makedirs(train_dir)
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    if not os.path.exists(val_dir) and perc_val is not None:
        os.makedirs(val_dir)
    
    def convert_png_file_path_change(roots, root_dir, new_dir):
        
        ## expand path 
        new_dir = os.path.expanduser(new_dir)
        root_dir = os.path.expanduser(root_dir)
    
        ## create directory if does not exist
        if not os.path.exists(new_dir):
            os.makedirs(new_dir)
        
        for i in roots: ## iterate through roots
            tif_path = os.path.join(root_dir,i+'.tif')
            tiff_path = os.path.join(root_dir,i+'.tiff')
            mask_path = os.path.join(root_dir,i+'_mask.png')
            json_path = os.path.join(root_dir,i+'.json')
            png_path = os.path.join(root_dir,i+'.png')
            seg_npy_path = os.path.join(root_dir,i+'_seg.npy')
            weight_npy_path = os.path.join(root_dir,i+'_weight.npy')
            nd2_path = os.path.join(root_dir,i+'.nd2')
  
            if nd2_chan is not None: ## copy to training directory!
                 shutil.copy2(nd2_path, os.path.join(new_dir,i+'.nd2'))
            else:
                # Open the TIFF image
                if not os.path.exists(png_path):
                    if os.path.exists(tif_path):
                        tif_load_image = Image.open(tif_path)
                    elif os.path.exists(tiff_path):
                        tif_load_image = Image.open(tiff_path)
                    else:
                        continue
                    png_image.save(png_path)
                if os.path.exists(png_path):
                    shutil.copy2(png_path, os.path.join(new_dir,i+'.png'))
      
            # ensure all have masks 
            if os.path.exists(mask_path):
                shutil.copy2(mask_path, os.path.join(new_dir,i+'_mask.png'))
            if os.path.exists(seg_npy_path):
                shutil.copy2(seg_npy_path, os.path.join(new_dir,i+'_seg.npy'))
            if os.path.exists(weight_npy_path):
                shutil.copy2(weight_npy_path, os.path.join(new_dir,i+'_weight.npy'))
      
    ## creating train and test subdirectories with png images + masks 
    convert_png_file_path_change(train_roots_all, root_dir, train_dir)
    convert_png_file_path_change(test_roots_all, root_dir, test_dir)
    if perc_val is not None:
        convert_png_file_path_change(val_roots_all, root_dir, val_dir)
    if len(large_root_names) > 1:
        convert_png_file_path_change(large_root_names, root_dir, large_dir)

  
