import sys
import os
import copy 

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
sys.path.insert(0, src_path)

# importing modules
from zf_cht_cell_counter import a06_deployed_loops as unf

model_name = ("stdgreyconv_original_07_24_2025_wgt_stch_hspcs_patch_split_weight_ckpt.pth")
comb_dir_name = ("wgt_stch_hspcs_patch_split")
base_dir = ("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images")
model_path = os.path.join(base_dir, "output", model_name)
root_dir = os.path.join(base_dir, comb_dir_name)
output_path = os.path.join(base_dir, "output", "testing")
aug_type = "original"
rgb_to_grey = "stdgreyconv"

unf.test_unet(model_path = model_path,
              root_dir = root_dir,  
              output_path = output_path,
              aug_type = aug_type,
              rgb_to_grey= rgb_to_grey, 
              batch_size = 16,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "hspc",
              weighted_BCEWithLogitsLoss = True, 
              starting_model = None,
              number_non_improve = 10, 
              implementation = "Unet")
