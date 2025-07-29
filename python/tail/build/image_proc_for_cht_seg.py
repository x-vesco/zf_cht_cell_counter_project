import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import os

from skimage.draw import ellipse
from skimage.measure import label, regionprops, regionprops_table
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import area_opening, area_closing, remove_small_objects
from skimage.transform import rotate
from skimage.io import imread

import a04_utils as utils
import a03_unet_functions as unf
def find_img_strides(img_width,
                    patch_height,
                    min_prop_overlap = None,
                    n_patches = None):
    if min_prop_overlap is None and n_patches is None:
        raise ValueError("Either min_prop_overlap or n_patches needs to be defined")
    if n_patches is None:
        n_patches_dbl = (img_width - patch_height) / (patch_height * (1 - min_prop_overlap)) + 1
        print("n_patches_dbl:", n_patches_dbl)
        n_patches = int(np.ceil(n_patches_dbl))
        print("n_patches:", n_patches)

    real_overlap = 1 - (img_width - patch_height) / (patch_height * (n_patches - 1))
    stride = (1 - real_overlap) * patch_height
    print("stride:", stride)

    starts = np.arange(0, img_width - patch_height + 1, stride).astype(int)
    ends = starts + patch_height

    return list(zip(starts, ends))

def create_crops(img, 
                 mask, 
                 seg_npy, 
                 root_name, 
                 stride_pairs, 
                 patch_height, 
                 center_r, 
                 center_c, 
                 cht_final_dim, 
                 patch_dir):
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
    pad_maxr = max(0, bb_maxr - img.shape[0])
    pad_minc = max(0, -bb_minc)
    pad_maxc = max(0, bb_maxc - img.shape[1])
    
    # Clip bounding box coordinates to stay inside image
    bb_minr = max(0, bb_minr)
    bb_maxr = min(img.shape[0], bb_maxr)
    bb_minc = max(0, bb_minc)
    bb_maxc = min(img.shape[1], bb_maxc)

    ## creating bounding box crop images and masks
    crop_img = img[bb_minr:bb_maxr, bb_minc:bb_maxc]
    crop_mask = mask[bb_minr:bb_maxr, bb_minc:bb_maxc]
    crop_cell_seg =  seg_npy[bb_minr:bb_maxr, bb_minc:bb_maxc]
    ## pad_width=((2, 1), (3, 2)) specifies padding:
    ## 2 rows at the top, 1 at the bottom.
    ## 3 columns on the left, 2 on the right.
    ## adding on padding if do not fit desired dimensions 
    crop_and_pad_mask = np.pad(crop_mask, ((pad_minr, pad_maxr), (pad_minc, pad_maxc)), mode = 'constant')
    crop_and_pad_img = np.pad(crop_img, ((pad_minr, pad_maxr), (pad_minc, pad_maxc), (0,0)), mode = 'constant')
    crop_and_pad_cell_seg = np.pad(crop_cell_seg, ((pad_minr, pad_maxr), (pad_minc, pad_maxc)), mode = 'constant')
    shape_crop_pad_mask = crop_and_pad_mask.shape
    shape_crop_pad_img = crop_and_pad_img.shape
    shape_crop_and_pad_cell_seg = crop_and_pad_cell_seg.shape
    
    assert shape_crop_pad_mask == shape_crop_and_pad_cell_seg, \
        f"Shape mismatch: mask {shape_crop_pad_mask} vs seg {shape_crop_and_pad_cell_seg}"

    for idx, p in enumerate(stride_pairs):
        patch_img = crop_and_pad_img[:, p[0]:p[1], :] 
        patch_mask = crop_and_pad_mask[:, p[0]:p[1]]
        patch_seg_npy =  crop_and_pad_cell_seg[:, p[0]:p[1]]
        
        patch_img_uint8 = (patch_img * 255).astype(np.uint8)
        if np.max(patch_mask) < 1.00001:
            patch_mask = (patch_mask * 255).astype(np.uint8)
        
        patch_suffix = f"_p{idx:02d}"
        new_mask_path = os.path.join(patch_dir,f"{root_name}{patch_suffix}_mask.png")
        new_image_path = os.path.join(patch_dir,f"{root_name}{patch_suffix}.png")
        new_seg_npy_path = os.path.join(patch_dir,f"{root_name}{patch_suffix}_seg.npy")

        ## saving mask, image, and seg_npy to new, specified directory
        patch_img_png = Image.fromarray(patch_img_uint8, mode="RGB")
        patch_mask_png = Image.fromarray(patch_mask, mode="L")
        patch_img_png.save(new_image_path)
        patch_mask_png.save(new_mask_path)
        np.save(new_seg_npy_path, patch_seg_npy)
        


    patches = sorted(os.listdir(patch_dir))
    large_img_rootname = large_img_filepath.replace(".png", "")
    large_img = Image.open(os.path.join(large_img_dir, large_img_filepath))
    large_img_np = np.array(large_img)

    patch_dims = []
    patch_paths = []
    patch_nps = []
    hspcs_mask_nps = []
    cht_seg_nps = []
    img_nps = []
    for pth in patches:
        if pth.startswith(large_img_rootname) and pth.endswith("_probs.npy"):
            patch_paths.append(pth)
            hspcs_mask_pth = pth.replace("_probs.npy", "_seg.npy")
            cht_seg_pth = pth.replace("_probs.npy", "_mask.png")
            img_pth = pth.replace("_probs.npy", ".png")
            patch_np = np.load(os.path.join(patch_dir, pth), allow_pickle = True)
            hspcs_mask_np = np.load(os.path.join(patch_dir, hspcs_mask_pth), allow_pickle = True)
            cht_seg_np = np.array(Image.open(os.path.join(patch_dir, cht_seg_pth)))
            img_np = np.array(Image.open(os.path.join(patch_dir, img_pth)))
            patch_nps.append(patch_np)
            hspcs_mask_nps.append(hspcs_mask_np)
            cht_seg_nps.append(cht_seg_np)
            patch_dims.append(patch_np.shape)
            img_nps.append(img_np)
            
    assert all(s == patch_dims[0] for s in patch_dims), "Not all patches have the same shape"
    pimg_height, pimg_width, img_channels = img_nps[0].shape

    patch_strides = find_img_strides(img_width = cht_final_dim,
                                    patch_height = patch_dims[0][0],
                                    min_prop_overlap = None,
                                    n_patches = len(patch_nps))
    ## zero map to add all together                                
    reconfig_probs_map = np.zeros((patch_dims[0][0], cht_final_dim))
    reconfig_hspcs_mask_map = np.zeros((patch_dims[0][0], cht_final_dim), dtype=np.uint16)
    reconfig_cht_seg_map = np.zeros((patch_dims[0][0], cht_final_dim))
    reconfig_img_map = np.zeros((patch_dims[0][0], cht_final_dim, img_channels))
    reconfig_count_map = np.zeros((patch_dims[0][0], cht_final_dim))

    for stride, path, probs, hspcs, cht, img in zip(patch_strides, patch_paths, patch_nps, hspcs_mask_nps, cht_seg_nps, img_nps):
        start_x, end_x = stride 
        reconfig_probs_map[:, start_x:end_x] += probs.squeeze()  # just in case (1, shape)
        reconfig_cht_seg_map[:, start_x:end_x] += cht.squeeze()  # just in case (1, shape)
        reconfig_img_map[:, start_x:end_x, :] += img.squeeze()  # just in case (1, shape)
        reconfig_count_map[:, start_x:end_x] += 1  # counts if region was implemented upon
        patch_hspcs = hspcs.squeeze()
        target_region = reconfig_hspcs_mask_map[:, start_x:end_x]
        mask_to_paste = (patch_hspcs > 0) & (target_region == 0) ## only paste where not mapped to 
        target_region[mask_to_paste] = patch_hspcs[mask_to_paste] 
        reconfig_hspcs_mask_map[:, start_x:end_x] = target_region ## write back into stitched mask


    ## averaging by number of counts at given location 
    reconfig_count_map[reconfig_count_map == 0] = 1 ## no zero divide 
    reconfig_probs_map /= reconfig_count_map
    reconfig_cht_seg_map /= reconfig_count_map
    reconfig_cht_seg_map = (reconfig_cht_seg_map > 127).astype(np.uint8) * 255 ## make sure binary 
    reconfig_img_map /= reconfig_count_map[:, :, np.newaxis] ## need to broadcast 3d
    
    ## saving images
    img_uint8 = (np.clip(reconfig_img_map, 0, 255)).astype(np.uint8)  # clamp and convert
    Image.fromarray(img_uint8).save(os.path.join(stitch_dir, f"{large_img_rootname}.png"))
    
    # Save mask as PNG (assumes 2D or 3-channel)
    mask_uint8 = (np.clip(reconfig_cht_seg_map, 0, 255)).astype(np.uint8)
    Image.fromarray(mask_uint8).save(os.path.join(stitch_dir, f"{large_img_rootname}_mask.png"))

    ## saving nps
    np.save(os.path.join(stitch_dir, f"{large_img_rootname}_probs.npy"), reconfig_probs_map)
    np.save(os.path.join(stitch_dir, f"{large_img_rootname}_seg.npy"), reconfig_hspcs_mask_map)
    
    print(f"{large_img_rootname}: unique cell integers {np.unique(reconfig_hspcs_mask_map)}")
    ## y_pred, img, mask, image_path, cht_binary -- in same order as compare_instance function
    return reconfig_probs_map, reconfig_img_map, reconfig_hspcs_mask_map, large_img_filepath, reconfig_cht_seg_map


def assemble_probs_per_dir(image_dir: str, 
                           patch_dir : str, 
                           cht_final_dim: int):
    '''
    args:
    image_dir (str) : path to a directory with all full-size images ((should be rotated and cropped))
    patch_dir (str): path to a directory with all crops, including _probs.npy for each image
    
    returns:
    ap_metrics_df (str): metrics for full-size images at image_dir/stitched dir
    '''
    if not os.path.isdir(image_dir):
        os.path.expanduser(image_dir)
    if not os.path.isdir(patch_dir):
        os.path.expanduser(patch_dir)
    ## get images
    images = [f for f in os.listdir(image_dir) if f.endswith(".png") and not f.endswith("_mask.png")]
    
    all_probs = []
    all_imgs = []
    all_hspcs = []
    all_img_paths = []
    all_cht_masks = []
    for img in images:
        output = assemble_prob_maps(large_img_filepath = img, 
                                       large_img_dir = image_dir,
                                       patch_dir = patch_dir, 
                                       cht_final_dim = cht_final_dim)
        prob_np, img_np, hspcs_np, img_path, cht_mask_np = output
        all_probs.append(prob_np)
        all_imgs.append(img_np)
        all_hspcs.append(hspcs_np)
        all_img_paths.append(img_path)
        all_cht_masks.append(cht_mask_np)

    ap_metrics_df, _,_ = unf.compare_instance_seg(y_pred=all_probs, 
                                                  img=all_imgs, 
                                                  mask=all_hspcs, 
                                                  image_path=all_img_paths, 
                                                  cht_binary=all_cht_masks, 
                                                  thresholds = [0.25, 0.50, 0.75], 
                                                  epoch=0,
                                                  train_test = "train",
                                                  cellprob_thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], 
                                                  med_cell_area=None, 
                                                  ninety_five_perc_area=None,
                                                  save_prob_maps = False)
    
                                              
    metric_output_dir = os.path.join(image_dir, "stitched")
    os.makedirs(metric_output_dir, exist_ok=True)
    metric_output_csv = os.path.join(
        metric_output_dir, 
        f"{os.path.basename(image_dir)}_stitched_ap_metrics.csv"
    )    
    print("Saving to:", metric_output_csv)
    print("Metric DataFrame shape:", ap_metrics_df.shape)
    ap_metrics_df.to_csv(metric_output_csv, index=False)                                                
                           
# # add this import so we can explicitly display figures
# from IPython.display import display

## example training setup if using masks truths that are from inference 
# root_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_test_images_original_size_masks'
# cht_train_dir = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_images_rotated_padded_by_predictions'
# patch_dir  =  '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_hspcs_patches_all'
# dir_image_proc_cht(root_dir = root_dir, cht_train_dir = cht_train_dir, patch_dir = patch_dir, print_img = False)




