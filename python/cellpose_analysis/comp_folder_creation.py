import copy
import sys
import os
import shutil
from typing import Optional
from datetime import datetime
from pathlib import Path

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
    smaller_path = Path(smaller_dir).expanduser() if smaller_dir else None
    larger_path = Path(larger_dir).expanduser() if larger_dir else None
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
            init_ph, cfd = cht_proc.dir_image_proc_cht(root_dir=os.path.join(str(new_large_dir), "full_img_split", n),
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
            print(f"Input patch_height={init_ph}, cht_final_dim={cfd}")
            _, small_cfd = cht_proc.dir_image_proc_cht(root_dir=os.path.join(str(new_small_dir), "full_img_split", n),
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
                
                

create_crop_image_folders(
    smaller_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/rename_keyence_dir",
    larger_dir =  "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/rename_chemscreen_dir",
    desired_ph = 128,
    folder_name_prefix = "fitting",
    combined_name = "combined", 
    perc_test = 0.1,
    perc_val = 0.1)    
