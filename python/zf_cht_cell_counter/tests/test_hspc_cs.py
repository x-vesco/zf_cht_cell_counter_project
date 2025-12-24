import sys
import os
import copy 
import shutil 

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
sys.path.insert(0, src_path)

# importing module
from zf_cht_cell_counter import a04_utils as utils


DIR = "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024/40x_stitched_edited_images"

other_DIR = "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024/40x_stitched_images"


run_count --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024/40x_stitched_images"  --img_type keyence --mode full --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/40x_keyence_inference"  --batch_size 4 --auto_rescale_cell_area 427

utils.resize_patch_height_by_cell(
      train_dir=DIR,
      original_ph=64,
      original_cell_area=9.5,
      min_ph=64,
      max_ph=None,
      comp_area=None)
      

        
