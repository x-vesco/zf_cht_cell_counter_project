import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional, Union, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.utils.image_io import path_to_np_rgbconv
from zf_cht_cell_counter.preproc.cht_patching import find_img_strides

def assemble_prob_maps(large_img_filepath: str, 
                       large_img_dir: str, 
                       target_dir: str,
                       cht_final_dim: Union[int, Tuple[int, int]],
                       patch_dir = None, 
                       validation = True,
                       ext_interest: str = "_probs.npy",
                       rgb_to_grey: str = "stdgreyconv",
                       aug_type: str = "original",
                       cutoff: Optional[int] = None):

    if patch_dir is None:
        raise ValueError("patch_dir must be provided")

    def max_dim_pad(arr):
        """
        Pad a 2D or 3D array to a square of side max(H,W), padding bottom/right.
        - fill= 0 of arr.dtype (typed zero)
        - fill in {'min','max','mean','median'}: computed from arr, cast to arr.dtype
        - fill = scalar: cast to arr.dtype
        """
        if arr.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D array, got ndim={arr.ndim}")
        H, W = arr.shape[:2]
        if H == W:
            return arr
        T = max(H, W)
        pad_h = T - H
        pad_w = T - W
        pads = ((0, pad_h), (0, pad_w)) if arr.ndim == 2 else ((0, pad_h), (0, pad_w), (0, 0))
        fill_value = arr.dtype.type(0)  # typed zero
        return np.pad(arr, pads, mode='constant', constant_values=fill_value)
     
    os.makedirs(target_dir, exist_ok = True)
    
    patches = sorted(os.listdir(patch_dir))
    large_img_rootname = large_img_filepath.replace(".png", "")

    def _patch_idx_for_root(name: str, root: str):
        m = re.fullmatch(rf"{re.escape(root)}_p(\d+)" + re.escape(ext_interest), name)
        if m is None:
            return None
        return int(m.group(1))

    patches = [
        nm for nm in os.listdir(patch_dir)
        if _patch_idx_for_root(nm, large_img_rootname) is not None
    ]
    patches.sort(key=lambda nm: _patch_idx_for_root(nm, large_img_rootname))
    
    ## loads in as the Inference should
    large_img_np = path_to_np_rgbconv(path=os.path.join(large_img_dir, large_img_filepath), rgb_to_grey=rgb_to_grey, aug_type=aug_type)
    ## getting height and width depending on arrangement
    H_l, W_l = (large_img_np.shape[:2] if large_img_np.ndim == 2 or large_img_np.shape[0] not in (1,3)
                else large_img_np.shape[1:3])
        
    def _resolve_final_width(cht_final_dim, cutoff, H, W) -> int:
        # int -> fixed width
        if isinstance(cht_final_dim, int):
            return cht_final_dim
        # tuple -> (low_width, high_width) depending on cutoff
        if isinstance(cht_final_dim, tuple) and len(cht_final_dim) == 2:
            low_w, high_w = cht_final_dim
            if cutoff is None:
                # if no cutoff, default to low width
                return low_w
            # choose by larger image side vs cutoff
            return high_w if max(H, W) > cutoff else low_w
        raise TypeError(f"cht_final_dim must be int or (int,int), got {type(cht_final_dim)}: {cht_final_dim}")
  
    W_final = _resolve_final_width(cht_final_dim, cutoff, H_l, W_l)
  
    patch_dims = []
    patch_paths = []
    patch_nps = []
    hspcs_mask_nps = []
    cht_seg_nps = []
    img_nps = [] ## for recreating .pngs
    img_norm_nps = [] ## for loading in images for watershed + fps
    for pth in patches:
        if pth.startswith(large_img_rootname) and pth.endswith(ext_interest):
            patch_paths.append(pth)
            img_pth = pth.replace(ext_interest, ".png")
            patch_np = np.load(os.path.join(patch_dir, pth), allow_pickle = True)
            
            img_np = np.array(Image.open(os.path.join(patch_dir, img_pth)))
            cht_seg_pth = pth.replace(ext_interest, "_mask.png")
            cht_seg_np = np.array(Image.open(os.path.join(patch_dir, cht_seg_pth)).convert("L"))
            cht_seg_np = (cht_seg_np >= 128).astype(np.uint8)
            
            ## image that is normalized according to model's augmentations
            img_norm = path_to_np_rgbconv(path=os.path.join(patch_dir, img_pth), 
                                          rgb_to_grey=rgb_to_grey, 
                                          aug_type=aug_type)
            
            ## now adding in extra dim when doing this
            if img_np.ndim == 2:
                img_np = img_np[..., None]   # -> (H, W, 1)
            elif img_np.ndim == 3:
                pass  # already good
            else:
                raise ValueError(f"Expected 2D or 3D image patch, got shape {img_np.shape}")

            # transposing if 3 dims off
            if img_norm.ndim == 3 and img_norm.shape[0] in (1, 3):
                img_norm = np.transpose(img_norm, (1, 2, 0))

            cht_seg_np =  max_dim_pad(cht_seg_np) ## make sure are HxW, where H=W
            patch_np = max_dim_pad(patch_np)
            img_np = max_dim_pad(img_np)
            img_norm = max_dim_pad(img_norm)
            cht_seg_nps.append(cht_seg_np)
            patch_nps.append(patch_np)
            img_nps.append(img_np)
            img_norm_nps.append(img_norm)
            patch_dims.append(patch_np.shape)
            if validation:
                hspcs_mask_pth = pth.replace(ext_interest, "_seg.npy")
                hspcs_mask_np = np.load(os.path.join(patch_dir, hspcs_mask_pth), allow_pickle = True)
                hspcs_mask_np = max_dim_pad(hspcs_mask_np)        
                hspcs_mask_nps.append(hspcs_mask_np)
    
    if not img_nps or not patch_nps or not img_norm_nps: ## if there are no images/patches we cannot for this sample
        return None
      
    assert all(s == patch_dims[0] for s in patch_dims), "Not all patches have the same shape"
    ph, pw, img_channels = img_nps[0].shape ## just taking from last one      

    patch_strides = find_img_strides(img_width = W_final,
                                    patch_height = patch_dims[0][0],
                                    min_prop_overlap = None,
                                    n_patches = len(patch_nps))
                                    
    ## zero map to add all together
    if  ext_interest == "_inst.npy":
        next_id = int(1) ## for count for "_inst.npy"
        reconfig_probs_map = np.zeros((patch_dims[0][0], W_final), dtype=np.int32)
    else:
        reconfig_probs_map = np.zeros((patch_dims[0][0], W_final), dtype=np.float32)
    reconfig_img_map = np.zeros((patch_dims[0][0], W_final, img_channels))
    reconfig_count_map = np.zeros((patch_dims[0][0], W_final))
    reconfig_cht_seg_map = np.zeros((patch_dims[0][0], W_final))
    ndim_norm = img_norm_nps[0].ndim
    H0 = patch_dims[0][0]
    if ndim_norm == 3:
        Cn = img_norm_nps[0].shape[2]
        reconfig_img_norm_map = np.zeros((H0, W_final, Cn), dtype=img_norm_nps[0].dtype)
    elif ndim_norm == 2:
        reconfig_img_norm_map = np.zeros((H0, W_final), dtype=img_norm_nps[0].dtype)
    else:
        print(f"img_norm must be 2D or 3D, got ndim={ndim_norm}, shape={img_norm_nps[0].shape}")
        
    if validation:
        reconfig_hspcs_mask_map = np.zeros((patch_dims[0][0], W_final), dtype=np.uint16)

    if validation:
        iterator = zip(patch_strides, patch_paths, patch_nps, cht_seg_nps, img_nps, img_norm_nps, hspcs_mask_nps)
    else:
        iterator = zip(patch_strides, patch_paths, patch_nps, cht_seg_nps, img_nps, img_norm_nps)

    for items in iterator:
        if validation:
            stride, path, probs, cht, img, img_norm, hspcs = items
        else:
            stride, path, probs, cht, img, img_norm = items

        start_x, end_x = stride
        sl_x   = slice(start_x, end_x)
        diff_x = end_x - start_x
        
        if validation:
            patch_hspcs = np.asarray(hspcs)
            if patch_hspcs.ndim == 3:
                if patch_hspcs.shape[0] == 1:
                    patch_hspcs = patch_hspcs[0]
                elif patch_hspcs.shape[-1] == 1:
                    patch_hspcs = patch_hspcs[..., 0]
            target_region = reconfig_hspcs_mask_map[:, sl_x]
            mask_to_paste = (patch_hspcs[:, :diff_x] > 0) & (target_region == 0)
            target_region[mask_to_paste] = patch_hspcs[mask_to_paste]
            reconfig_hspcs_mask_map[:, sl_x] = target_region
        
        if ext_interest == "_probs.npy":
            tile_probs = np.asarray(probs).squeeze().astype(np.float32, copy=False)
            tile_probs = tile_probs[:, :diff_x]
            reconfig_probs_map[:, sl_x] += tile_probs
        elif ext_interest == "_inst.npy": ## instance segmentation -- left-to-right
            inst = np.asarray(probs)
            if inst.ndim == 3:
                inst = inst.squeeze()
            inst = inst.astype(np.int32, copy=False)
            inst = inst[:, :diff_x]
        
            n_uniq = np.unique(inst)
            n_uniq = n_uniq[n_uniq != 0]
            if n_uniq.size:
                remap = {loc_id: gid for gid, loc_id in enumerate(n_uniq, start=next_id)}
                next_id += len(n_uniq)
                ## iterating through slice-spec and global instance labels
                
                area_int = reconfig_probs_map[:, sl_x]  # view
                for loc_id, gid in remap.items():
                    m = (inst == loc_id)
                    write = (area_int == 0) & m
                    if write.any():
                        area_int[write] = gid
                reconfig_probs_map[:, sl_x] = area_int
        
        # always accumulate these; average/binarize later
        reconfig_img_map[:, sl_x, :] += np.asarray(img).astype(np.float32, copy=False)
        if img_norm.ndim == 3:
            reconfig_img_norm_map[:, sl_x, :] += img_norm[:, :diff_x, :]
        elif img_norm.ndim == 2:
            reconfig_img_norm_map[:, sl_x] += img_norm[:, :diff_x]
        else:
            print(f"img_norm must be 2D or 3D, got {img_norm.ndim=} {img_norm.shape=}")

        reconfig_cht_seg_map[:, sl_x] += np.asarray(cht)[:, :diff_x].astype(np.float32, copy=False)
        reconfig_count_map[:, sl_x]   += 1.0

    reconfig_count_map[reconfig_count_map == 0] = 1.0
    if ext_interest == "_probs.npy":
        reconfig_probs_map /= reconfig_count_map
    
    reconfig_img_map  /= reconfig_count_map[:, :, np.newaxis]
    reconfig_cht_seg_map = (reconfig_cht_seg_map / reconfig_count_map >= 0.5).astype(np.uint8)
    denom2d = np.maximum(reconfig_count_map, 1.0) 
    if reconfig_img_norm_map.ndim == 3:
        reconfig_img_norm_map /= denom2d[:, :, None]
    elif reconfig_img_norm_map.ndim == 2:
        reconfig_img_norm_map /= denom2d
    else:
        print(f"reconfig_img_norm_map must be 2D or 3D, got {reconfig_img_norm_map.ndim=} {reconfig_img_norm_map.shape=}")

    ## saving images
    img_uint8 = (np.clip(reconfig_img_map, 0, 255)).astype(np.uint8).squeeze() # clamp and convert
    Image.fromarray(img_uint8).save(os.path.join(target_dir, f"{large_img_rootname}.png"))
    ## saving nps
    np.save(os.path.join(target_dir, f"{large_img_rootname}{ext_interest}"), reconfig_probs_map)
    # Save mask as PNG (assumes 2D or 3-channel)
    mask_uint8 = (reconfig_cht_seg_map * 255).astype(np.uint8)
    Image.fromarray(mask_uint8).save(os.path.join(target_dir, f"{large_img_rootname}_mask.png"))

    if validation:
        np.save(os.path.join(target_dir, f"{large_img_rootname}_seg.npy"), reconfig_hspcs_mask_map)
        print(f"{large_img_rootname}: unique cell integers {np.unique(reconfig_hspcs_mask_map)}")
            
    if validation:
        return (reconfig_probs_map, 
                reconfig_img_norm_map, 
                reconfig_hspcs_mask_map, 
                os.path.join(target_dir, f"{large_img_rootname}.png"), 
                reconfig_cht_seg_map)
    else:
        return (reconfig_probs_map, 
                reconfig_img_norm_map, 
                os.path.join(target_dir, f"{large_img_rootname}.png"),
                reconfig_cht_seg_map)

def assemble_probs_per_dir(image_dir: str, 
                           patch_dir : str,
                           cht_final_dim: Union[int, Tuple[int, int]],
                           target_dir: Optional[str] = None, 
                           validation: bool = True,
                           cellprob_thresholds: list = [0.5],
                           med_cell_area: float = 10,
                           ninety_five_perc_area: float = 15,
                           thresholds: list = np.arange(0.2, 0.95, 0.05, dtype=float).tolist(), 
                           metric_save_name = None,
                           target_sub_dir = None,
                           ext_interest: str = "_probs.npy",
                           aug_type: str = "original",
                           rgb_to_grey: str = "rgb",
                           cutoff: Optional[int] = None,
                           save_inst_maps: bool = False):
    '''
    args:
    image_dir (str) : path to a directory with all full-size images ((should be rotated and cropped))
    patch_dir (str): path to a directory with all crops, including _probs.npy for each image
    ext_interest (str): default "_probs.npy" -- the segmentation that we are mapping together 
                                "_inst.npy" for froundational models that have own instance seg methods
    returns:
    ap_metrics_df (str): metrics for full-size images at image_dir/stitched dir
    '''
    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
    
    image_dir = str(image_dir)
    patch_dir = str(patch_dir)

    if not os.path.isdir(image_dir):
        os.path.expanduser(image_dir)
    if not os.path.isdir(patch_dir):
        os.path.expanduser(patch_dir)
        
    if target_dir is None:
        target_dir = image_dir.replace(os.path.basename(image_dir), "stitched")
        if target_sub_dir is not None:
            target_dir = os.path.join(target_dir, target_sub_dir)

    if not os.path.isdir(target_dir):
        os.makedirs(target_dir, exist_ok = True)

    root_samples_name = os.path.basename(os.path.dirname(image_dir))
    if image_dir.endswith("validation") or image_dir.endswith("crop_and_rotated"):
        if metric_save_name is None:
            metric_save_name = (f"{root_samples_name}_cellcounts_{date_mm_dd_yyyy}.csv")
        else:
            metric_save_name = (f"{metric_save_name}_cellcounts_{date_mm_dd_yyyy}.csv")
        metric_output_csv = os.path.join(os.path.dirname(target_dir), metric_save_name)
    else:
        if metric_save_name is None:
            metric_save_name = (f"{root_samples_name}_cellcounts_{date_mm_dd_yyyy}.csv")
        metric_output_csv = os.path.join(target_dir, metric_save_name)
          
    ## get images
    EXCLUDE_SUFFIXES = ("_mask.png", "_cellseg.png", "_croprot.png", "_full.png", "_overlap.png")
    
    images = [
        p.name
        for p in Path(image_dir).iterdir()
        if p.is_file()
        and p.suffix.lower() == ".png"
        and not any(p.name.endswith(s) for s in EXCLUDE_SUFFIXES)
    ]    
    all_probs = []
    all_imgs = []
    all_hspcs = []
    all_img_paths = []
    all_cht_masks = []
    for img in images:
        output = assemble_prob_maps(large_img_filepath = img, 
                                       large_img_dir = image_dir,
                                       patch_dir = patch_dir,
                                       target_dir = target_dir,
                                       cht_final_dim = cht_final_dim,
                                       validation = validation,
                                       ext_interest = ext_interest,
                                       rgb_to_grey = rgb_to_grey,
                                       aug_type = aug_type,
                                       cutoff = cutoff)
        if output is None:
            print(f"No patches for {img}")
        elif len(output) == 5:
            prob_np, img_np, hspcs_np, img_path, cht_mask_np = output
            all_hspcs.append(hspcs_np)
            all_cht_masks.append(cht_mask_np)
            all_probs.append(prob_np)
            all_imgs.append(img_np)
            all_img_paths.append(img_path)
        elif len(output) == 4:
            prob_np, img_np, img_path, cht_mask_np = output
            all_cht_masks.append(cht_mask_np)
            all_probs.append(prob_np)
            all_imgs.append(img_np)
            all_img_paths.append(img_path)
        else:
          raise ValueError("Should be 4 or 5 value output from assemble_prob_maps\n as no cell ground truths for inference")
    
    if not validation:
        all_hspcs = None
        thresholds = [0.25, 0.50, 0.75]
    
    print(f"Cell segmentation image found at {target_dir}")
    ap_metrics_df, _,_ = compare_instance_seg(y_pred=all_probs, 
                                                    img=all_imgs, 
                                                    mask=all_hspcs, 
                                                    image_path=all_img_paths, 
                                                    cht_binary=all_cht_masks, 
                                                    thresholds = thresholds, 
                                                    epoch=0,
                                                    train_test = "train",
                                                    cellprob_thresholds = cellprob_thresholds, 
                                                    med_cell_area=med_cell_area, 
                                                    ninety_five_perc_area=ninety_five_perc_area,
                                                    save_prob_maps = False,
                                                    save_inst_maps = save_inst_maps,
                                                    save_fps_dir = target_dir,
                                                    )
    if validation:
        term = "Validation Full-Image Metrics"
    else:
        term = "Full-Image Counts"
        
    print(f"Saving {term} to:", metric_output_csv)
    print(f"{term} DataFrame shape:", ap_metrics_df.shape)
    ap_metrics_df.to_csv(metric_output_csv, index=False)

    return metric_output_csv 
