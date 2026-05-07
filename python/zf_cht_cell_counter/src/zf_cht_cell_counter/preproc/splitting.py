import os
import random
import shutil
from typing import Optional, Literal
from PIL import Image
from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name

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
            if f.lower().endswith(("_mask.png", "_mask.npy", ".json", ".tif", ".tiff", ".png", ".npy"))
            and not is_blocked_model_input_name(f)            
        })

    hspc_annot_names = []
    hspc_no_annot_names = []
    large_root_names = []
    checked_root_names = []
    for root_name in root_names:
        tif_check = os.path.join(root_dir,root_name+'.tif')
        tiff_check = os.path.join(root_dir,root_name+'.tiff')
        png_check = os.path.join(root_dir,root_name+'.png')
        npy_check = os.path.join(root_dir,root_name+'.npy')
        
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
            elif os.path.exists(npy_check):
                import numpy as np
                arr = np.load(npy_check, mmap_mode="r")
                check_h, check_w = arr.shape[:2]
                fp_check = None                
            else:
                print(f"Cannot check image dimensions for {root_name} (no .png/.tif/.tiff found)")
                continue

            if fp_check is not None:
                with Image.open(fp_check) as im:
                    check_w, check_h = im.size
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
            npy_path = os.path.join(root_dir,i+'.npy')            
            seg_npy_path = os.path.join(root_dir,i+'_seg.npy')
            weight_npy_path = os.path.join(root_dir,i+'_weight.npy')
            mask_npy_path = os.path.join(root_dir,i+'_mask.npy')            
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
                elif os.path.exists(npy_path):
                    shutil.copy2(npy_path, os.path.join(new_dir,i+'.npy'))
                    
            # ensure all have masks 
            if os.path.exists(mask_path):
                shutil.copy2(mask_path, os.path.join(new_dir,i+'_mask.png'))
            elif os.path.exists(mask_npy_path):
                shutil.copy2(mask_npy_path, os.path.join(new_dir,i+'_mask.npy'))                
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
        if not os.path.exists(large_dir):
            os.makedirs(large_dir)
        convert_png_file_path_change(large_root_names, root_dir, large_dir)
