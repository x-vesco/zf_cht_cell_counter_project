import os
import re
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Union, Tuple, Dict, Any, List
import numpy as np
import pandas as pd
import shutil
from PIL import Image
from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name, resolve_model_input_path_from_base
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.utils.image_io import path_to_np_rgbconv, _load_seg_mask, load_binary_cht
from zf_cht_cell_counter.preproc.cht_patching import find_img_strides
from skimage.transform import rotate
from skimage.measure import label, regionprops
from skimage.filters import threshold_otsu, gaussian
from skimage.morphology import area_closing, remove_small_objects

def assemble_prob_maps(
    large_img_filepath: Optional[str], 
    large_img_dir: Optional[str], 
    target_dir: str,
    cht_final_dim: Union[int, Tuple[int, int]],
    patch_dir = None, 
    validation = True,
    ext_interest: str = "_probs.npy",
    rgb_to_grey: str = "stdgreyconv",
    aug_type: str = "original",
    cutoff: Optional[int] = None,
    roi_meta: Optional[pd.Series | dict[str, Any]] = None,
    nd2_chan: str = "G",
    nd2_rgb_index: str = "GR",
    average_ext_interest: Optional[Tuple[str, ...]] = ("_probs.npy", "_weight.npy"),
    ):
                         
    if large_img_filepath is None and roi_meta is None:
        raise ValueError(f"large_img_filepath or roi_meta must be declared")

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
    patch_dir_path = Path(patch_dir).expanduser()
    patch_dir = str(patch_dir_path)
    patch_dir_entries = sorted(os.listdir(patch_dir))
    
    if large_img_filepath is not None:
        large_img_path = Path(large_img_filepath).expanduser()
        large_img_rootname = large_img_path.stem
        if not large_img_path.is_absolute() and large_img_dir is not None:
            large_img_path = Path(large_img_dir).expanduser() / large_img_path
        large_img_filepath = str(large_img_path)
    elif roi_meta is not None and "root_name" in roi_meta:
        large_img_rootname = str(roi_meta["root_name"])
    else:
        raise ValueError("Need either large_img_filepath or roi_meta['root_name'] for assemble_prob_maps")

    def _patch_match(name: str, root: str, suffix_pattern: str):
        # Match <root>_p4 / <root>_p04 / <root>_p_04 and return
        # (numeric patch index, patch stem without the prediction/input suffix).
        m = re.fullmatch(rf"({re.escape(root)}_p_?([0-9]+))" + suffix_pattern, name)
        if m is None:
            return None
        return int(m.group(2)), m.group(1)

    def _patch_idx_for_prediction(name: str, root: str):
        return _patch_match(name, root, re.escape(ext_interest))
      
    def _patch_idx_for_input(name: str, root: str):
        if is_blocked_model_input_name(name):
            return None
        return _patch_match(name, root, r"(?:\.[^.]+)?")

    prediction_by_idx = {}
    prediction_stem_by_idx = {}
    for nm in patch_dir_entries:
        match = _patch_idx_for_prediction(nm, large_img_rootname)
        if match is None:
            continue
        idx, stem = match
        prediction_by_idx[idx] = nm
        prediction_stem_by_idx[idx] = stem

    input_stem_by_idx = {}
    for nm in patch_dir_entries:
        match = _patch_idx_for_input(nm, large_img_rootname)
        if match is None:
            continue
        idx, stem = match
        input_stem_by_idx.setdefault(idx, stem)

    input_patch_indices = set(input_stem_by_idx)
    patch_indices = sorted(input_patch_indices | set(prediction_by_idx))
    missing_prediction_indices = [idx for idx in patch_indices if idx not in prediction_by_idx]
    if missing_prediction_indices:
        preview = ", ".join(str(idx) for idx in missing_prediction_indices[:10])
        suffix = "..." if len(missing_prediction_indices) > 10 else ""
        print(
            f"[assemble_prob_maps] {large_img_rootname}: "
            f"{len(missing_prediction_indices)} patches missing {ext_interest}; "
            f"using empty maps for patch indices {preview}{suffix}"
        )

    if roi_meta is None:
        ## loads as inference
        large_img_np = path_to_np_rgbconv(
            path=large_img_filepath,
            nd2_rgb_index=nd2_rgb_index,
            dtype=np.uint8,
            prefer_norm_npy=False,
            nd2_channel=nd2_chan,
            rgb_to_grey=rgb_to_grey,
            squeeze=True,
            aug_type=aug_type
            )

        ## getting height and width depending on arrangement
        H_l, W_l = (large_img_np.shape[:2] if large_img_np.ndim == 2 or large_img_np.shape[0] not in (1,3)
                    else large_img_np.shape[1:3])
    else:
        H_l = int(roi_meta.get("full_height", roi_meta.get("patch_height", roi_meta.get("cht_final_dim", 0))))
        W_l = int(roi_meta.get("full_width", roi_meta.get("cht_final_dim", 0)))
        if H_l <= 0:
            H_l = int(roi_meta.get("cht_final_dim", 512))
        if W_l <= 0:
            W_l = int(roi_meta.get("cht_final_dim", 512))
    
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

    def _candidate_patch_stems(root: str, idx: int) -> list[str]:
        return [
            f"{root}_p{idx}",
            f"{root}_p{idx:02d}",
            f"{root}_p_{idx}",
            f"{root}_p_{idx:02d}",
        ]

    def _copy_patch_inputs_from_source(src_base: str, dst_base: str) -> None:
        src_path = Path(resolve_model_input_path_from_base(src_base))
        dst_path = Path(dst_base + src_path.suffix.lower())
        if not dst_path.exists():
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dst_path)
        for suffix in ("_seg.npy", "_mask.png", "_mask.npy", "_norm.npy"):
            sidecar = src_path.with_name(f"{src_path.stem}{suffix}")
            if sidecar.exists():
                shutil.copy2(sidecar, Path(f"{dst_base}{suffix}"))

    def _resolve_patch_input_base(patch_stem: str, patch_idx: int) -> str:
        candidate_stems = []
        for stem in [patch_stem, input_stem_by_idx.get(patch_idx), *_candidate_patch_stems(large_img_rootname, patch_idx)]:
            if stem and stem not in candidate_stems:
                candidate_stems.append(stem)

        for stem in candidate_stems:
            base = os.path.join(patch_dir, stem)
            try:
                resolve_model_input_path_from_base(base)
                return base
            except FileNotFoundError:
                pass

        if large_img_dir is not None:
            for stem in candidate_stems:
                src_base = os.path.join(large_img_dir, stem)
                try:
                    dst_base = os.path.join(patch_dir, patch_stem)
                    _copy_patch_inputs_from_source(src_base, dst_base)
                    return dst_base
                except FileNotFoundError:
                    pass
        return os.path.join(patch_dir, patch_stem)
      
    for patch_idx in patch_indices:
        pth = prediction_by_idx.get(patch_idx)
        patch_stem = input_stem_by_idx.get(patch_idx) or prediction_stem_by_idx.get(patch_idx) or f"{large_img_rootname}_p{patch_idx}"
        patch_paths.append(pth if pth is not None else f"{patch_stem}{ext_interest}")
        patch_base = _resolve_patch_input_base(patch_stem, patch_idx)
        img_path = resolve_model_input_path_from_base(patch_base)
        img_np = path_to_np_rgbconv(
            path=img_path,
            nd2_rgb_index=nd2_rgb_index,
            dtype=np.uint8,
            prefer_norm_npy=False,
            nd2_channel=nd2_chan,
            rgb_to_grey="rgb",
            squeeze=False,
            aug_type="original"
        )
        print(f"IMG NP {np.max(img_np)}")
        
        img_norm = path_to_np_rgbconv(
            path=img_path,
            nd2_rgb_index=nd2_rgb_index,
            dtype=np.float32,
            prefer_norm_npy=False,
            nd2_channel=nd2_chan,
            rgb_to_grey=rgb_to_grey,
            squeeze=False,
            aug_type=aug_type
        )

        if pth is None:
            pred_shape = img_norm.shape[:2]
            pred_dtype = np.int32 if ext_interest == "_inst.npy" else np.float32
            patch_np = np.zeros(pred_shape, dtype=pred_dtype)
        else:
            patch_np = np.load(os.path.join(patch_dir, pth), allow_pickle=True)
            
        cht_seg_np, cht_path  = load_binary_cht(
            img_base=patch_base,
            dtype=np.uint8,
            add_channel_dim=False,
        )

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
            hspcs_mask_pth = f"{patch_stem}_seg.npy"
            hspcs_mask_path = os.path.join(patch_dir, hspcs_mask_pth)
            if os.path.exists(hspcs_mask_path):
                hspcs_mask_np = np.load(hspcs_mask_path, allow_pickle=True)
            else:
                hspcs_mask_np = np.zeros(patch_np.shape[:2], dtype=np.uint16)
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
    ## because they are accumulation
    reconfig_img_map = np.zeros((patch_dims[0][0], W_final, img_channels), np.float32)
    reconfig_count_map = np.zeros((patch_dims[0][0], W_final), np.float32)
    reconfig_cht_seg_map = np.zeros((patch_dims[0][0], W_final), np.float32)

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
    if ext_interest in average_ext_interest:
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

    reconfig_img_map = np.clip(reconfig_img_map, 0, 255).astype(np.uint8)
    def print_arr_stats(name, arr):
        arr = np.asarray(arr)
    
        print(f"{name}:")
        print(f"  shape: {arr.shape}")
        print(f"  dtype: {arr.dtype}")
    
        if arr.size == 0:
            print("  range: empty")
            return
    
        finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr
    
        if finite.size == 0:
            print("  range: no finite values")
            return
    
        print(f"  min: {finite.min()}")
        print(f"  max: {finite.max()}")
        print(f"  mean: {finite.mean()}")
        print(f"  unique preview: {np.unique(arr)[:10]}")
    print_arr_stats("reconfig_img_map init", reconfig_img_map)
    print_arr_stats("reconfig_count_map init", reconfig_count_map)
    print_arr_stats("reconfig_cht_seg_map init", reconfig_cht_seg_map)

    ## saving images
    img_disp = np.asarray(reconfig_img_map)
    # If patch images are float-normalized [0,1], scale to display range before uint8 cast.
    if np.issubdtype(img_disp.dtype, np.floating):
        finite_max = float(np.nanmax(img_disp)) if img_disp.size else 0.0
        if finite_max <= 1.0:
            img_disp = img_disp * 255.0
    img_uint8 = np.clip(img_disp, 0, 255).astype(np.uint8).squeeze()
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

def assemble_probs_per_dir(image_dir: Optional[str], 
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
                           save_inst_maps: bool = False,
                           roi_meta_df: Optional[Union[str, Path, pd.DataFrame]] = None,
                           stitch_weight_maps: bool = False,                           
                           debug: bool = False):
    '''
    args:
    image_dir (str) : path to a crop_and_rotated directory with all full-size images
    patch_dir (str): path to a directory with all crops, including _probs.npy for each image
    ext_interest (str): default "_probs.npy" -- the segmentation that we are mapping together 
                                "_inst.npy" for froundational models that have own instance seg methods
    stitch_weight_maps (bool): when True, also stitch matching ``*_weight.npy``
        patches and save one ``<root>_weight.npy`` per assembled image.                                
    returns:
    ap_metrics_df (str): metrics for full-size images at image_dir/stitched dir
    '''
    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
    
    image_dir_path = Path(image_dir).expanduser() if image_dir is not None else None
    patch_dir_path = Path(patch_dir).expanduser()
    if image_dir_path is not None and not image_dir_path.is_dir():
        raise FileNotFoundError(f"image_dir does not exist: {image_dir_path}")
    if not patch_dir_path.is_dir():
        raise FileNotFoundError(f"patch_dir does not exist: {patch_dir_path}")

    if image_dir_path is not None:
        image_dir_path = image_dir_path.resolve()
    patch_dir_path = patch_dir_path.resolve()

    image_dir = str(image_dir_path) if image_dir_path is not None else None
    patch_dir = str(patch_dir_path)
    
    second_target_root = image_dir if image_dir is not None else patch_dir
    if target_dir is None:
        if second_target_root is None:
            raise ValueError("Either image_dir or patch_dir must be provided when target_dir is None.")
        target_dir = Path(second_target_root).parent / "stitched"
        if target_sub_dir is not None:
            target_dir = target_dir / target_sub_dir
        target_dir = str(target_dir)        

    if not os.path.isdir(target_dir):
        os.makedirs(target_dir, exist_ok = True)

    root_samples_name = os.path.basename(os.path.dirname(str(second_target_root)))
    if debug:
        print(f"[assemble_probs_per_dir] image_dir={image_dir}")
        print(f"[assemble_probs_per_dir] patch_dir={patch_dir}")
        print(f"[assemble_probs_per_dir] target_dir={target_dir}")
        print(f"[assemble_probs_per_dir] validation={validation}, ext_interest={ext_interest}, aug_type={aug_type}")
    
    if str(second_target_root).endswith(("validation", "crop_and_rotated", "patches")):
        if metric_save_name is None:
            metric_save_name = (f"{root_samples_name}_cellcounts_{date_mm_dd_yyyy}.csv")
        else:
            metric_save_name = (f"{metric_save_name}_cellcounts_{date_mm_dd_yyyy}.csv")
        metric_output_csv = os.path.join(os.path.dirname(target_dir), metric_save_name)
    else:
        if metric_save_name is None:
            metric_save_name = (f"{root_samples_name}_cellcounts_{date_mm_dd_yyyy}.csv")
        metric_output_csv = os.path.join(target_dir, metric_save_name)

    if roi_meta_df is not None:
        if isinstance(roi_meta_df, (str, Path)):
            roi_df = pd.read_csv(roi_meta_df)
        elif isinstance(roi_meta_df, pd.DataFrame):
            roi_df = roi_meta_df.copy()
        else:
            raise TypeError("roi_meta_df must be a path or pandas DataFrame")
        if "root_name" not in roi_df.columns:
            raise ValueError("roi_meta_df must include a 'root_name' column")
        iterator = [
            (str(row["root_name"]), None, row.to_dict())
            for _, row in roi_df.iterrows()
        ]          
        if debug:
            print(f"[assemble_probs_per_dir] roi_meta_df rows={len(roi_df)}")        
    else:
        if image_dir_path is None:
            raise ValueError("image_dir must be provided when roi_meta_df is not used")
        image_paths = sorted(
            p for p in image_dir_path.iterdir()
            if p.is_file()
            and p.name.lower().endswith((".nd2", ".png", ".npy"))
            and not p.name.lower().endswith(("_mask.npy", "_mask.png", "_seg.npy", "_weight.npy", "_norm.npy"))
            and not is_blocked_model_input_name(p.name)
        )
        iterator = [
            (img_path.stem, str(img_path), None)
            for img_path in image_paths
        ]
        
    all_probs = []
    all_imgs = []
    all_hspcs = []
    all_img_paths = []
    all_cht_masks = []
    ## these are root_names for roi_meta_df
    if debug:
        print(f"[assemble_probs_per_dir] iterator length={len(iterator)}")
    for idx, (root_name, img, roi_meta) in enumerate(iterator):
        if debug:
            print(f"[assemble_probs_per_dir] processing {idx+1}/{len(iterator)} root={root_name} img={img}")      
        output = assemble_prob_maps(
            large_img_filepath=img,
            large_img_dir=image_dir,
            patch_dir=patch_dir,
            target_dir=target_dir,
            cht_final_dim=cht_final_dim,
            validation=validation,
            ext_interest=ext_interest,
            rgb_to_grey=rgb_to_grey,
            aug_type=aug_type,
            cutoff=cutoff,
            roi_meta=roi_meta,
        )

        if stitch_weight_maps and ext_interest != "_weight.npy":
            assemble_prob_maps(
                large_img_filepath=img,
                large_img_dir=image_dir,
                patch_dir=patch_dir,
                target_dir=target_dir,
                cht_final_dim=cht_final_dim,
                validation=validation,
                ext_interest="_weight.npy",
                rgb_to_grey=rgb_to_grey,
                aug_type=aug_type,
                cutoff=cutoff,
                roi_meta=roi_meta,
            )        
        if output is None:
            print(f"No patches for {img}")
            if debug:
                patch_hits = [nm for nm in os.listdir(patch_dir) if nm.startswith(f"{root_name}_p") and nm.endswith(ext_interest)]
                print(f"[assemble_probs_per_dir] expected patch pattern {root_name}_p*{ext_interest}, matches={len(patch_hits)}")
                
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

def rebuild_stitched_from_fullsize(
    source_dir: Union[str, Path],
    geom_config: Optional[Union[str, Path]] = None,
    target_dir: Optional[Union[str, Path]] = None,
    stitched_dict_name: str = "stitched_geom_rebuild.npy",
    recreate_overlap: bool = True,
    patch_height: Optional[Union[int, Tuple[int, int], List[int]]] = None,
    cht_final_dim: Optional[Union[int, Tuple[int, int], List[int]]] = None,
    rotation_marigin: Optional[float]= None,
) -> Dict[str, Any]:
    """
    Recreate crop-and-rotated style outputs from full-size files using geometry metadata.

    Expected source file stems:
      - ``<root>.png`` (full image)
      - ``<root>_mask.png`` (CHT mask; used for ROI + CHT restriction)
      - optional ``<root>_inst.npy`` (instance predictions)
      - optional ``<root>_seg.npy`` (instance labels / GT)

    Geometry metadata is loaded from ``geom_config`` (if provided) and matched by
    ``root_name``. If ``geom_config`` is omitted, geometry is inferred directly
    from each ``_mask.png`` + image using mask centroid/orientation plus supplied
    ``patch_height`` and ``cht_final_dim``.
    The function applies flip/rotation + center crop/pad to generate ROI-aligned files
    and writes outputs under ``source_dir.parent / "stitched"`` by default.
    A summary dictionary is saved as ``stitched_dict_name`` in that folder.
    """
    source_dir = Path(source_dir).expanduser().resolve()
    if target_dir is None:
        target_dir = source_dir.parent / "stitched"
    target_dir = Path(target_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    if not source_dir.is_dir():
        raise FileNotFoundError(f"source_dir does not exist: {source_dir}")

    gdict: Dict[str, Any] = {}
    geom_path: Optional[Path] = None
    if geom_config is not None:
        geom_path = Path(geom_config).expanduser().resolve()
        if not geom_path.is_file():
            raise FileNotFoundError(f"geom_config does not exist: {geom_path}")
        with open(geom_path, "r", encoding="utf-8") as f:
            gdict = json.load(f)
    def _normalize_dim_spec(val: Any, name: str) -> Optional[Union[int, Tuple[int, int]]]:
        """
        Accept scalar int-like values or two-value list/tuple specs.
        Two-value specs are interpreted as (<= cutoff, > cutoff).
        """
        if val is None:
            return None
        if isinstance(val, float) and pd.isna(val):
            return None
        if isinstance(val, np.ndarray):
            val = val.tolist()
        if isinstance(val, str):
            sval = val.strip()
            if sval == "":
                return None
            # allow strings like "(512, 768)" or "[512,768]" from CSVs
            if (sval.startswith("(") and sval.endswith(")")) or (sval.startswith("[") and sval.endswith("]")):
                sval = sval[1:-1]
            parts = [p.strip() for p in sval.split(",") if p.strip() != ""]
            if len(parts) == 1:
                return int(float(parts[0]))
            if len(parts) >= 2:
                return (int(float(parts[0])), int(float(parts[1])))
            return None
        if isinstance(val, (list, tuple)):
            if len(val) == 0:
                return None
            if len(val) == 1:
                return int(val[0])
            return (int(val[0]), int(val[1]))
        return int(val)

    if patch_height is not None:
        gdict["patch_height"] = _normalize_dim_spec(patch_height, "patch_height")
    if cht_final_dim is not None:
        gdict["cht_final_dim"] = _normalize_dim_spec(cht_final_dim, "cht_final_dim")

    def _to_rows(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        for k in ("roi_meta_rows", "roi_meta", "images", "entries"):
            val = cfg.get(k)
            if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict):
                return val
        if isinstance(cfg.get("roi_meta"), dict):
            rows: List[Dict[str, Any]] = []
            for root_nm, spec in cfg["roi_meta"].items():
                if isinstance(spec, dict):
                    row = dict(spec)
                    row.setdefault("root_name", root_nm)
                    rows.append(row)
            if rows:
                return rows
        roi_csv = cfg.get("roi_meta_csv") or cfg.get("roi_meta_path")
        if roi_csv:
            roi_csv_path = Path(roi_csv).expanduser()
            if geom_path is not None and not roi_csv_path.is_absolute():
                roi_csv_path = (geom_path.parent / roi_csv_path).resolve()
            if roi_csv_path.is_file():
                return pd.read_csv(roi_csv_path).to_dict(orient="records")
        raise ValueError(
            "Could not find roi metadata in geom_config. "
            "Expected roi_meta_rows/list or roi_meta_csv/roi_meta_path."
        )

    if geom_config is not None:
        try:
            roi_rows = _to_rows(gdict)
            by_root = {str(r["root_name"]): r for r in roi_rows if "root_name" in r}
        except ValueError:
            by_root = {}
    else:
        by_root = {}

    def _rotate_like_preproc(arr: np.ndarray, row: Dict[str, Any], is_mask: bool = False) -> np.ndarray:
        out = arr
        if bool(row.get("flip_lr", False)):
            out = np.fliplr(out)
        ang = float(row.get("rot_angle_deg", row.get("rot_angle", 0.0)) or 0.0)
        if abs(ang) > 1e-8:
            order = 0 if is_mask else 1
            out = rotate(
                out,
                ang,
                center=(float(row.get("cx", row.get("x_mask"))), float(row.get("cy", row.get("y_mask")))),
                resize=False,
                order=order,
                preserve_range=True,
            ).astype(arr.dtype, copy=False)
        return out

    def _crop_pad(
        arr: np.ndarray,
        center_r: int,
        center_c: int,
        out_h: int,
        out_w: int,
        fill_value: int = 0,
    ) -> np.ndarray:
        h, w = arr.shape[:2]
        half_h = int(out_h) // 2
        half_w = int(out_w) // 2
        bb_minr, bb_maxr = center_r - half_h, center_r + half_h
        bb_minc, bb_maxc = center_c - half_w, center_c + half_w

        pad_minr = max(0, -bb_minr)
        pad_maxr = max(0, bb_maxr - h)
        pad_minc = max(0, -bb_minc)
        pad_maxc = max(0, bb_maxc - w)

        bb_minr = max(0, bb_minr)
        bb_maxr = min(h, bb_maxr)
        bb_minc = max(0, bb_minc)
        bb_maxc = min(w, bb_maxc)
        crop = arr[bb_minr:bb_maxr, bb_minc:bb_maxc]

        if arr.ndim == 2:
            pads = ((pad_minr, pad_maxr), (pad_minc, pad_maxc))
        else:
            pads = ((pad_minr, pad_maxr), (pad_minc, pad_maxc), (0, 0))
        return np.pad(crop, pads, mode="constant", constant_values=fill_value)

    stitched_dict: Dict[str, Any] = {}
    exclude_suffixes = ("_mask.png", "_cellseg.png", "_croprot.png", "_full.png", "_overlap.png")
    candidate_img_paths = [
        p for p in sorted(source_dir.glob("*.png"))
        if not any(p.name.endswith(sfx) for sfx in exclude_suffixes)
    ]

    stitched_cutoff = gdict.get("stitch_cutoff", None)
    if stitched_cutoff is not None:
        stitched_cutoff = int(stitched_cutoff)
    cfd_cfg = _normalize_dim_spec(gdict.get("cht_final_dim"), "cht_final_dim")
    if (
        stitched_cutoff is not None
        and isinstance(cfd_cfg, (list, tuple))
        and len(cfd_cfg) == 2
    ):
        low_bucket = []
        high_bucket = []
        for p in candidate_img_paths:
            with Image.open(p) as im:
                img_hw_max = max(im.size[0], im.size[1])
            if img_hw_max > stitched_cutoff:
                high_bucket.append(p)
            else:
                low_bucket.append(p)
        iter_img_paths = low_bucket + high_bucket
    else:
        iter_img_paths = candidate_img_paths

    for img_path in iter_img_paths:
        root = img_path.stem
        row = by_root.get(root)
        if row is None:
            row = {}

        mask_path = source_dir / f"{root}_mask.png"
        if not mask_path.is_file():
            continue

        img_np = np.array(Image.open(img_path))
        if img_np.ndim == 2:
            img_np = img_np[..., None]
        mask_np = (np.array(Image.open(mask_path).convert("L")) > 0).astype(np.uint8)
        
        def _resolve_dim(val, default_val, img_hw_max: int):
            if val is not None and pd.isna(val):
                val = None
            if default_val is not None and isinstance(default_val, float) and pd.isna(default_val):
                default_val = None
            chosen = _normalize_dim_spec(val if val is not None else default_val, "dim")
            if isinstance(chosen, tuple):
                cutoff = stitched_cutoff
                # if two dims are provided but no cutoff, default to first (smaller-image) value
                if cutoff is None:
                    return int(chosen[0])
                return int(chosen[1]) if int(img_hw_max) > int(cutoff) else int(chosen[0])
            if chosen is None:
                return None
            return int(chosen)

        patch_h = _resolve_dim(
            row.get("patch_height"),
            gdict.get("patch_height"),
            img_hw_max=max(img_np.shape[:2]),
        )
        cht_w = _resolve_dim(
            row.get("cht_final_dim"),
            gdict.get("cht_final_dim"),
            img_hw_max=max(img_np.shape[:2]),
        )
        if patch_h is None or cht_w is None:
            raise ValueError(
                f"Missing patch_height/cht_final_dim for {root}. "
                "Define them in geom_config/roi_meta or pass patch_height and cht_final_dim."
            )

        if "center_r" in row and "center_c" in row and not pd.isna(row["center_r"]) and not pd.isna(row["center_c"]):
            center_r = int(row["center_r"])
            center_c = int(row["center_c"])
        else:
            ys, xs = np.nonzero(mask_np > 0)
            if ys.size == 0 or xs.size == 0:
                raise ValueError(f"Cannot infer center for {root}: mask labelling is empty and no center in geom_config")
            center_r = int((int(ys.min()) + int(ys.max())) // 2)
            center_c = int((int(xs.min()) + int(xs.max())) // 2)
            row["center_r"] = center_r
            row["center_c"] = center_c

        if ("rot_angle_deg" not in row and "rot_angle" not in row) or pd.isna(row.get("rot_angle_deg", np.nan)):
            mask_lbl = label(mask_np > 0)
            regs = regionprops(mask_lbl)
            if regs:
                largest = max(regs, key=lambda r: r.area)
                y_mask, x_mask = largest.centroid
                orient = largest.orientation

                if img_np.ndim == 3 and img_np.shape[2] >= 3:
                    img_np_grey = (0.299 * img_np[..., 0] + 0.587 * img_np[..., 1] + 0.114 * img_np[..., 2]).astype(np.uint8)
                elif img_np.ndim == 3 and img_np.shape[2] == 1:
                    img_np_grey = img_np[..., 0].astype(np.uint8)
                else:
                    img_np_grey = img_np.squeeze().astype(np.uint8)

                z = gaussian(img_np_grey, sigma=2)
                x = threshold_otsu(z)
                bw = z > x
                bw = area_closing(bw, area_threshold=100)
                bw = remove_small_objects(bw, min_size=20)
                labels_fish = label(bw)
                regions_fish = regionprops(labels_fish)
                h, w = img_np_grey.shape[:2]
                if len(regions_fish) == 0:
                    y_fish, x_fish = (h / 2.0, w / 2.0)
                else:
                    poss_fish_body = max(regions_fish, key=lambda r: r.area)
                    y_fish, x_fish = poss_fish_body.centroid

                delta_centroid_y = y_mask - y_fish
                if delta_centroid_y >= 0:
                    rot_angle = 90 - np.degrees(orient)
                else:
                    rot_angle = 270 - np.degrees(orient)

                flip_lr = (
                    rotation_marigin is not None
                    and (180 - rotation_marigin) < rot_angle < (180 + rotation_marigin)
                )
                row["cx"] = float(x_mask)
                row["cy"] = float(y_mask)
                row["flip_lr"] = bool(flip_lr)
                row["rot_angle_deg"] = 0.0 if flip_lr else float(rot_angle)
            else:
                row["cx"] = float(center_c)
                row["cy"] = float(center_r)
                row["flip_lr"] = False
                row["rot_angle_deg"] = 0.0

        img_roi = _crop_pad(
            _rotate_like_preproc(img_np, row, is_mask=False),
            center_r,
            center_c,
            patch_h,
            cht_w,
            fill_value=0,
        )
        mask_roi = _crop_pad(
            _rotate_like_preproc(mask_np, row, is_mask=True),
            center_r,
            center_c,
            patch_h,
            cht_w,
            fill_value=0,
        )
        mask_roi = (mask_roi > 0).astype(np.uint8)

        img_save = target_dir / f"{root}.png"
        mask_save = target_dir / f"{root}_mask.png"
        Image.fromarray(img_roi.squeeze().astype(np.uint8)).save(img_save)
        Image.fromarray((mask_roi * 255).astype(np.uint8), mode="L").save(mask_save)

        entry: Dict[str, Any] = {
            "root_name": root,
            "meta": row,
            "output_png": str(img_save),
            "output_mask_png": str(mask_save),
        }

        for ext in ("_inst.npy", "_seg.npy"):
            src_npy = source_dir / f"{root}{ext}"
            if not src_npy.is_file():
                continue
            arr =  _load_seg_mask(src_npy)
            is_masky = ext in ("_inst.npy", "_seg.npy")            
            arr_roi = _crop_pad(
                _rotate_like_preproc(arr, row, is_mask=is_masky),
                center_r,
                center_c,
                patch_h,
                cht_w,
                fill_value=0,
            )
            if ext in ("_inst.npy", "_seg.npy"):
                arr_roi = arr_roi.astype(np.int32, copy=False)
                arr_roi[mask_roi == 0] = 0
            out_npy = target_dir / f"{root}{ext}"
            np.save(out_npy, arr_roi)
            entry[f"output{ext}"] = str(out_npy)

        stitched_dict[root] = entry

        if recreate_overlap and f"output_inst.npy" in entry and f"output_seg.npy" in entry:
            compare_instance_seg(
                y_pred=np.load(entry["output_inst.npy"], allow_pickle=True),
                img=np.array(Image.open(img_save)),
                mask=np.load(entry["output_seg.npy"], allow_pickle=True),
                image_path=str(img_save),
                cht_binary=np.array(Image.open(mask_save).convert("L")) > 0,
                thresholds=[0.5],
                epoch=0,
                train_test="stitched",
                save_prob_maps=False,
                save_inst_maps=False,
                save_fps_dir=str(target_dir),
            )
        print(f"Proccessed for root {root}")

    dict_path = target_dir / stitched_dict_name
    np.save(dict_path, stitched_dict, allow_pickle=True)
    return {"stitched_dir": str(target_dir), "dict_path": str(dict_path), "n_images": len(stitched_dict)}
