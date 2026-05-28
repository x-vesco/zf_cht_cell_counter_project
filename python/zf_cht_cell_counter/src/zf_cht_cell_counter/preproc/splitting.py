import os
import random
from typing import Optional, Literal
from PIL import Image
import shutil
from pathlib import Path

from zf_cht_cell_counter.utils.file_io import (
    _collect_model_input_paths,
    resolve_model_input_path_from_base,
    _link_or_copy
)
from zf_cht_cell_counter.preproc.datasets import _get_spatial_hw

def split_existing_split_dirs(
    *,
    source_split_roots: list[Path],
    destination_root: Path,
    cutoff_dim: int,
) -> tuple[Path, Path, bool]:
    """Copy existing split dirs into full/large subsets using png_train_test_part path logic."""

    full_split_dir = destination_root / "full_img_split"
    large_split_dir = destination_root / "large_img_split"
    has_large = False
    for split_name in ("train", "test", "validation"):
        full_dest = full_split_dir / split_name
        large_dest = large_split_dir / split_name
        full_dest.mkdir(parents=True, exist_ok=True)
        large_dest.mkdir(parents=True, exist_ok=True)
        seen_stems: set[str] = set()

        for split_root in source_split_roots:
            src = split_root / split_name
            if not src.is_dir():
                continue
            stems = sorted({
                os.path.splitext(os.path.basename(p))[0]
                for p in _collect_model_input_paths(src)
            })
            for stem in stems:
                if stem in seen_stems:
                    continue
                try:
                    img_p = Path(resolve_model_input_path_from_base(os.path.join(src, stem)))
                except Exception:
                    continue
                h, w = _get_spatial_hw(img_p)
                is_large = w > cutoff_dim or h > cutoff_dim
                dst = large_dest if is_large else full_dest
                if is_large:
                    has_large = True
                copy_paths = [
                    img_p,
                    src / f"{stem}_mask.png",
                    src / f"{stem}_seg.npy",
                    src / f"{stem}_weight.npy",
                    src / f"{stem}_mask.npy",
                ]
                for fp in copy_paths:
                    if fp.exists():
                        _link_or_copy(fp, dst / fp.name)
                seen_stems.add(stem)

    return full_split_dir, large_split_dir, has_large
  
def png_train_test_part(root_dir,
                        new_dir, 
                        perc_test = 0.2, 
                        perc_val = None,
                        max_dim: Optional[int] = None,
                        nd2_chan: Optional[Literal["R","G","B","B","GREY"]] = None,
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
    root_names = [
        os.path.splitext(os.path.basename(p))[0]
        for p in _collect_model_input_paths(root_dir)
    ]
        
    hspc_annot_names = []
    hspc_no_annot_names = []
    large_root_names = []
    checked_root_names = []
    for root_name in root_names:

        src_image_path = resolve_model_input_path_from_base(os.path.join(root_dir, root_name))        
        check_h, check_w = _get_spatial_hw(src_image_path)
        if isinstance(max_dim, int):
            if check_h <= max_dim and check_w <= max_dim:
                checked_root_names.append(root_name)
            else:
                large_root_names.append(root_name)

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
            mask_path = os.path.join(root_dir,i+'_mask.png')
            seg_npy_path = os.path.join(root_dir,i+'_seg.npy')
            weight_npy_path = os.path.join(root_dir,i+'_weight.npy')
            mask_npy_path = os.path.join(root_dir,i+'_mask.npy')

            try:
                src_image_path = resolve_model_input_path_from_base(os.path.join(root_dir, i))
            except Exception:
                continue
            
            _link_or_copy(src_image_path, os.path.join(new_dir, os.path.basename(src_image_path)))                  
            # ensure all have masks 
            if os.path.exists(mask_path):
                _link_or_copy(mask_path, os.path.join(new_dir,i+'_mask.png'))
            elif os.path.exists(mask_npy_path):
                _link_or_copy(mask_npy_path, os.path.join(new_dir,i+'_mask.npy'))                
            if os.path.exists(seg_npy_path):
                _link_or_copy(seg_npy_path, os.path.join(new_dir,i+'_seg.npy'))
            if os.path.exists(weight_npy_path):
                _link_or_copy(weight_npy_path, os.path.join(new_dir,i+'_weight.npy'))
      
    ## creating train and test subdirectories with png images + masks 
    convert_png_file_path_change(train_roots_all, root_dir, train_dir)
    convert_png_file_path_change(test_roots_all, root_dir, test_dir)
    if perc_val is not None:
        convert_png_file_path_change(val_roots_all, root_dir, val_dir)
        
    if len(large_root_names) > 1:
        if not os.path.exists(large_dir):
            os.makedirs(large_dir)
        convert_png_file_path_change(large_root_names, root_dir, large_dir)
