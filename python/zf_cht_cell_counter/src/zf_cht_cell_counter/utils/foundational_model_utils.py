import copy
import sys
import os
import shutil
from typing import Optional
from datetime import datetime
from pathlib import Path
import numpy as np
import torch 
import torch.nn.functional as F

## allow for relabelling
from skimage.segmentation import relabel_sequential
from skimage import io


# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)

from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc

def create_crop_image_folders(
    smaller_dir: Optional[str] = None,
    larger_dir: Optional[str] = None,
    desired_ph: Optional[int] = None,
    folder_name_prefix = "fitting",
    combined_name = "combined", 
    perc_test = 0.1,
    perc_val = 0.1):
    '''
    args:
    smaller_dir: (str): path to directory with smaller CHTs
    larger_dir: (str): path to directory with larger CHTs
    desired_ph: (int): (optional) desired patch height
    folder_name_prefix: (str): (optional) prefix to new directories with /patches
    combined_name(str): (optional) first word in new name of combined directory
    perc_test (flt): % of images used for in-loop testing
    perc_val (flt): % of images used for post-training full-image validation 
    
    returns:
    if both folders
      combined_dir, new_small_dir, new_large_dir
    else
        new_small_dir, new_large_dir
    '''
    smaller_path = Path(smaller_dir).expanduser().resolve() if smaller_dir else None
    larger_path = Path(larger_dir).expanduser().resolve() if larger_dir else None
    init_ph = desired_ph if desired_ph else None
    
        ## creating overlapping CHT patches in patch_dir -- will write over init_ph if NoneType
    if perc_val:
        names = ["train", "test", "validation"]
    else:
        names = ["train", "test"]
        
    if larger_path.exists(): 
        new_large_dir = larger_path.parent / f"{folder_name_prefix}_{larger_path.name}"
        new_large_dir.mkdir(parents=True, exist_ok=True)
        
        ## split up images according to chosen split
        prp.png_train_test_part(larger_path,
                                new_large_dir / "full_img_split",
                                perc_test = perc_test,
                                perc_val = perc_val,
                                max_dim = 5000)
        
        ## find appropiate width of cht crop (cfd)
        cfd = None
        for n in names:
            print(f"Processing: {n}")
            print(f"Input patch_height={init_ph}, cht_final_dim={cfd}")
            init_ph, cfd, _ = cht_proc.dir_image_proc_cht(root_dir=os.path.join(str(new_large_dir), "full_img_split", n),
                                                       cht_train_dir = os.path.join(str(new_large_dir), "crop_and_rotated", n),
                                                       patch_dir =  os.path.join(str(new_large_dir), "patches", n),
                                                       patch_height = init_ph,
                                                       cht_final_dim = cfd,
                                                       print_img = False,
                                                       rotation_marigin = None)
  
    if smaller_path.exists(): 
        new_small_dir = smaller_path.parent / f"{folder_name_prefix}_{smaller_path.name}"
        new_small_dir.mkdir(parents=True, exist_ok=True)
        
        ## split up images according to chosen split
        prp.png_train_test_part(smaller_path,
                                new_small_dir / "full_img_split",
                                perc_test = perc_test,
                                perc_val = perc_val,
                                max_dim = 5000)
        
        ## find appropiate width of cht crop (cfd)
        small_cfd = None
        for n in names:
            print(f"Processing: {n}")
            print(f"Input patch_height={init_ph}, cht_final_dim={small_cfd}")
            _, small_cfd, _ = cht_proc.dir_image_proc_cht(root_dir=os.path.join(str(new_small_dir), "full_img_split", n),
                                                       cht_train_dir = os.path.join(str(new_small_dir), "crop_and_rotated", n),
                                                       patch_dir =  os.path.join(str(new_small_dir), "patches", n),
                                                       patch_height = init_ph,
                                                       cht_final_dim = small_cfd,
                                                       print_img = False,
                                                       rotation_marigin = None)
                                              
    if smaller_path.exists() and larger_path.exists(): 
        combined_dir = Path(smaller_path.parent / f"{combined_name}_{smaller_path.name}_{larger_path.name}")
        combined_dir.mkdir(parents=True, exist_ok=True)
        
        splits = ["full_img_split", "crop_and_rotated", "patches"]
        for split in splits:
            for n in names:
                comb_dst = combined_dir / split / n
                og_small = new_small_dir / split / n  
                og_large = new_large_dir / split / n  
                shutil.copytree(str(og_small), str(comb_dst), dirs_exist_ok=True)
                shutil.copytree(str(og_large), str(comb_dst), dirs_exist_ok=True)
        return str(combined_dir), str(new_small_dir), str(new_large_dir)
    else:
        if smaller_path.exists(): 
            return str(new_small_dir)
        if larger_path.exists(): 
            return str(new_large_dir)
                
def to_grayscale(arr: np.ndarray) -> np.ndarray:
    """
    Convert RGB numpy array to grayscale.

    args: 
    array : np.ndarray (3, H, W) or (H, W, 3)

    Returns
    -------
    np.ndarray (H, W) ((grayscale))
    """
    gray_weights = np.array([0.2989, 0.5870, 0.1140])

    if arr.ndim != 3 or 3 not in arr.shape:
        raise ValueError("Input must have 3 channels in either (H, W, 3) or (3, H, W) format")

    if arr.shape[-1] == 3:  # (H, W, 3)
        gray = np.tensordot(arr, gray_weights, axes=([-1], [0]))
    elif arr.shape[0] == 3:  # (3, H, W)
        gray = np.tensordot(gray_weights, arr, axes=([0], [0]))
    else:
        raise ValueError("Invalid array shape")

    return gray.astype(arr.dtype)

def label_data_extract_patch(
    patch_dir: str,
    scale_factor: int | float | None = None,
    as_gray: bool = False,
    labelled: bool = True,
    final_hw: int | None = None,
):
    """
    Collects patch images (HWC) from `patch_dir`, optionally resizes by `scale_factor`
    or to an explicit `final_hw` (H, W). If both are provided, `final_hw` wins.
    """
    import os
    import numpy as np
    import torch
    import torch.nn.functional as F
    import skimage.io as io

    patch_dir = os.path.expanduser(patch_dir)
    assert os.path.isdir(patch_dir), f"patch_dir not found: {patch_dir}"

    # Determine whether we should resize at all
    do_scale = (final_hw is not None) or (
        scale_factor is not None and abs(float(scale_factor) - 1.0) > 1e-6
    )

    data: list[np.ndarray] = []
    clean_roots: list[str] = []
    if labelled:
        labels: list[np.ndarray] = []
        mask_data: list[np.ndarray] = []

    for fname in os.listdir(patch_dir):
        if not (
            fname.endswith(".png")
            and not fname.endswith("_mask.png")
            and not fname.endswith("cellseg.png")
            and not fname.endswith("_croprot.png")
        ):
            continue

        png_path = os.path.join(patch_dir, fname)
        mask_image = png_path.replace(".png", "_mask.png")
        seg_npy_mask = png_path.replace(".png", "_seg.npy")

        img = io.imread(png_path)  # H,W or H,W,C

        # ensure HWC for downstream
        if img.ndim == 2:
            img = img[..., None]  # H,W,1

        # Decide resize target
        if do_scale:
            if final_hw is not None:
                target_hw = (int(final_hw), int(final_hw))  # (H,W)
            else:
                sf = float(scale_factor)  # scale_factor must be not None here
                h, w = img.shape[:2]
                target_hw = (max(1, int(round(h * sf))), max(1, int(round(w * sf))))

            # --- resize image (bilinear) ---
            img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()  # 1,C,H,W
            img_up = F.interpolate(img_t, size=target_hw, mode="bilinear", align_corners=False)
            img_hwc = img_up.squeeze(0).permute(1, 2, 0).cpu().numpy()  # H',W',C
        else:
            img_hwc = img

        # grayscale option (keep HWC)
        if as_gray:
            if img_hwc.ndim == 3 and img_hwc.shape[2] > 1:
                img_hwc = (
                    0.299 * img_hwc[..., 0]
                    + 0.587 * img_hwc[..., 1]
                    + 0.114 * img_hwc[..., 2]
                )[..., None]
            elif img_hwc.ndim == 2:
                img_hwc = img_hwc[..., None]

        # scale to [0,1] float32
        img_hwc = img_hwc.astype(np.float32) / 255.0

        data.append(img_hwc)
        clean_roots.append(fname)

        # --- labels/masks (optional) ---
        if labelled and os.path.exists(seg_npy_mask) and os.path.exists(mask_image):
            seg_np = np.load(seg_npy_mask, allow_pickle=True)  # H,W (int labels)
            cht_raw = io.imread(mask_image)                    # H,W
            cht_bin = (cht_raw > 0).astype(np.int32)

            if do_scale:
                # reuse same target_hw computed above
                if final_hw is not None:
                    target_hw = (int(final_hw), int(final_hw))
                else:
                    sf = float(scale_factor)
                    h, w = seg_np.shape[:2]
                    target_hw = (max(1, int(round(h * sf))), max(1, int(round(w * sf))))

                seg_t = torch.from_numpy(seg_np)[None, None].float()     # 1,1,H,W
                msk_t = torch.from_numpy(cht_bin)[None, None].float()
                seg_up = F.interpolate(seg_t, size=target_hw, mode="nearest")
                msk_up = F.interpolate(msk_t, size=target_hw, mode="nearest")
                seg_np = seg_up.squeeze(0).squeeze(0).round().to(torch.int32).cpu().numpy()
                cht_bin = msk_up.squeeze(0).squeeze(0).round().to(torch.int32).cpu().numpy()

            labels.append(seg_np.astype(np.int32, copy=False))
            mask_data.append(cht_bin.astype(np.int32, copy=False))

        # small debug print to prove resizing happened (first few only)
        if len(data) <= 3 and do_scale:
            orig_h, orig_w = io.imread(png_path).shape[:2]
            new_h, new_w = data[-1].shape[:2]
            used = f"final_hw={final_hw}" if final_hw is not None else f"scale_factor={scale_factor}"
            print(f"[{fname}] {used}  orig=({orig_h},{orig_w})  new=({new_h},{new_w})")

    if labelled:
        return clean_roots, data, labels, mask_data
    else:
        return clean_roots, data

def label_data_extract_fn(roots, 
                          root_dir, 
                          new_dir, 
                          simple_proc=True, 
                          cht_crop=False):
    """
    Converts TIFF images to PNG format, moves them to a new directory, and handles associated mask files.
    Args:
        roots (list): List of root names for the images.
        root_dir (str): Directory where the original TIFF images and masks are located.
        new_dir (str): Directory where the converted PNG images and masks will be saved.
        og_seg_npy (bool): If False, will create dictionary for images. If True, will copy the original .seg.npy files.
        ****simple_proc must be True for crop_cht to be False at this moment***
    """
    ## expand path 
    new_dir = os.path.expanduser(new_dir)
    root_dir = os.path.expanduser(root_dir)

    ## create directory if does not exist
    if not os.path.exists(new_dir):
        os.makedirs(new_dir)
    
    data = []
    labels = []
    clean_roots = []
    mask_data = []
    for i in roots:
        tif_image = os.path.join(root_dir,i+'.tif')
        mask_image = os.path.join(root_dir,i+'_mask.png')
        png_path = os.path.join(root_dir,i+'.png')
        seg_npy_mask = os.path.join(root_dir,i+'_seg.npy')

        # ensure all have masks 
        if os.path.exists(mask_image):
            shutil.copy(png_path, os.path.join(new_dir,i+'.png'))
            shutil.copy(mask_image, os.path.join(new_dir,i+'_mask.png'))
        else:
            print(f"No mask_png path for {png_path}")
        if os.path.exists(seg_npy_mask) and os.path.exists(png_path) and os.path.exists(mask_image) and simple_proc == True:
            img = io.imread(png_path) # Convert TIFF to numpy array
            img_tp = np.transpose(img, (2, 0, 1)) 
            ## converting to float32 per cellpose documentation 
            img_tp_rescale = img_tp.astype(np.float32) / 255.0
            cht_mask = io.imread(mask_image)
            cht_mask = (cht_mask / 255.0).astype(int)
            print(f"Shape of image {i}: {img_tp_rescale.shape}")
            print(f"Max pix of image {i}: {np.max(img_tp_rescale)}")
            ## creating np from mask
            seg_nump = np.load(seg_npy_mask, allow_pickle=True)
            if cht_crop:
                labels_cht = label(cht_mask)
                rp_cht = regionprops(labels_cht)
                area_int_cht = max(rp_cht, key=lambda r: r.area) ## getting object with largest area
                no_pad_minr, no_pad_minc, no_pad_maxr, no_pad_maxc = area_int_cht.bbox
                ## give 5 pixel padding to increase inference at boundaries
                minr = max(no_pad_minr-5, 0)
                minc = max(no_pad_minc-5, 0)
                maxr = max(no_pad_maxr+5, cht_mask.shape[0])
                maxc = max(no_pad_maxc+5, cht_mask.shape[1])
                seg_nump = seg_nump[minr:maxr, minc:maxc]
                cht_mask = cht_mask[minr:maxr, minc:maxc]
                img_tp_rescale = img_tp_rescale[:, minr:maxr, minc:maxc] ## has different n of dim
            data.append(img_tp_rescale)
            labels.append(seg_nump)
            clean_roots.append(i)
            mask_data.append(cht_mask)
        elif os.path.exists(seg_npy_mask) and simple_proc == False:
            # Open the TIFF image
            tif_load_image = Image.open(tif_image)
            # Convert the image to JPEG format
            png_image = tif_load_image.convert("RGB")
            # Save the JPEG image
            png_image.save(png_path)
            shutil.copy(seg_npy_mask, os.path.join(new_dir,i+'_seg.npy')) 
        else:  
            print(f"No _seg.npy path for {seg_npy_mask}")
    return clean_roots, data, labels, mask_data

def relabel_seg(list_nps):
    '''
    function: relabel a list of integer-labelled instance seg labels to be 0,1,2. . . indexed
    '''  
    seq_list = []
    for arr in list_nps:
        relab, _, _ = relabel_sequential(arr)
        seq_list.append(relab.astype(np.uint16))
    return(seq_list)    
        
  
