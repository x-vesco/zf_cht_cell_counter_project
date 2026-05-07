import os
import shutil

import numpy as np
import torch
from PIL import Image

from torchvision.transforms import Resize
from torchvision.transforms.functional import InterpolationMode

from zf_cht_cell_counter.utils.image_check import check_sigmoid

def gen_original_dimension_mask(pred_mask, 
                                og_dimensions, 
                                padding,
                                cellprob_threshold = 0.5):
    '''
    pred_mask(np_array) : predicted mask for interpolated, resized (shrunk) images
    og_dimensions(tuple of 2 integers): should by WidthXHeight of original image
    padding(tuple: 4 of two integers): padding that created original larger, square image that was subsequently interpolated
    '''
    ## previous padding that created large square image before OG interpolation
    prev_left_pad, prev_top_pad, prev_right_pad, prev_bottom_pad = padding

    large_square_height = int(prev_top_pad + prev_bottom_pad +og_dimensions[1])
    large_square_width = int(prev_left_pad + prev_right_pad + og_dimensions[0])
    
    if large_square_width != large_square_height:
      raise ValueError(f"Height ({large_square_height}) and Width ({large_square_width}) are not equal")

    ## calculate cutoff points
    right_slice_dim = large_square_height-prev_right_pad
    top_slice_dim = large_square_height-prev_top_pad
    
    if isinstance(pred_mask, torch.Tensor):
        y_probs = check_sigmoid(pred_mask)
        y_probs = y_probs.detach().cpu().numpy()  ## cleaning up y_pred to be binary label
        y_probs = y_probs.squeeze()
    elif isinstance(pred_mask, np.ndarray):
        y_probs = check_sigmoid(pred_mask)
        y_probs = y_probs.squeeze()
    else:
        raise TypeError("y_probs map type is {type(ypd)} not np.ndarray or .Tensor")
      
    yb = (y_probs >= cellprob_threshold).astype(np.uint8)
    pil = Image.fromarray((yb * 255).astype(np.uint8))

    resize_square_mask = Resize((large_square_height, large_square_height), interpolation=InterpolationMode.NEAREST)
    large_square_pred_mask = resize_square_mask(pil)
    
    # back to numpy, and restore 0/1 or 0/1/2/3/4/...N for cells
    large_square_pred_mask_np = np.array(large_square_pred_mask)
      
    y0, y1 = prev_top_pad, prev_top_pad + og_dimensions[1]
    x0, x1 = prev_left_pad, prev_left_pad + og_dimensions[0]
    og_image = large_square_pred_mask_np[y0:y1, x0:x1]
    return(og_image)

def gen_original_dimension_mask_batchwise(
    y_pred, 
    paths, 
    padding, 
    wh_og_dim, 
    cellprob_threshold=0.5,
    down_path=None,
    mask_output_mode: str = "auto",    
):
    """
    y_pred (Tensor[B,...]): model outputs for B images
    paths (List[str] length B): original image filepaths
    padding (Tensor[B,4]): per-sample (left,top,right,bottom)
    wh_og_dim (Tensor[B,2]): per-sample (orig_w,orig_h)
    down_path (str or None): optional subdirectory name under each image dir
                             where outputs (and copied originals) are written.
    """
    for pred, pad, og, path in zip(y_pred, padding, wh_og_dim, paths):
        left, top, right, bottom = pad.tolist()
        orig_w, orig_h = og.tolist()
        # generate mask from prediction
        mask = gen_original_dimension_mask(
            pred_mask=pred,
            og_dimensions=(orig_w, orig_h),
            padding=(left, top, right, bottom),
            cellprob_threshold=cellprob_threshold,
        )

        # path into directory + filename + base name
        path_dir, filename = os.path.split(path)
        base, _ = os.path.splitext(filename) ## take out original extension
        
        ## output directory choice
        if down_path is not None:
            out_dir = os.path.join(path_dir, down_path)
        else:
            out_dir = path_dir
        os.makedirs(out_dir, exist_ok=True)

        # Optionally copy the original image into out_dir
        if down_path is not None:
            copied_img_path = os.path.join(out_dir, filename)
            if not os.path.exists(copied_img_path):
                shutil.copy(path, copied_img_path)

            ## keep paired *_seg.npy labels with split outputs so
            ## downstream crop/rotate can process rotated labels too
            seg_src = os.path.join(path_dir, f"{base}_seg.npy")
            seg_dst = os.path.join(out_dir, f"{base}_seg.npy")
            if os.path.exists(seg_src) and not os.path.exists(seg_dst):
                shutil.copy(seg_src, seg_dst)

        # mask is always saved as _mask.png:
        mask_path = os.path.join(out_dir, f"{base}_mask.png")
        Image.fromarray(mask).save(mask_path)

        if mask_output_mode not in {"auto", "png", "npy"}:
            raise ValueError(f"mask_output_mode must be one of auto/png/npy, got {mask_output_mode}")
        inferred_mode = "npy" if os.path.splitext(filename)[1].lower() == ".npy" else "png"
        save_mode = inferred_mode if mask_output_mode == "auto" else mask_output_mode
        if save_mode == "npy":
            mask_path = os.path.join(out_dir, f"{base}_mask.npy")
            np.save(mask_path, mask.astype(np.uint8, copy=False))
        else:
            mask_path = os.path.join(out_dir, f"{base}_mask.png")
            Image.fromarray(mask).save(mask_path)
            
        # print if mask has valid dims and was saved
        if np.max(mask) > 254 and os.path.exists(mask_path):
            print(f"Successfully saved mask for {filename}")
            
