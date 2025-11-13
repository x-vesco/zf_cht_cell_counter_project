import sys
import os
import copy 
import shutil
from pathlib import Path
import numpy as np
import json
import re 
# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
sys.path.insert(0, src_path)

# importing modules
from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a02_dataset_transformations as tfm
from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter import a06_deployed_loops as unf

base_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images")
comb_dir_new = os.path.join(base_dir, 'comb_cs_stch')

  ## TRAINING VARIABLES
aug_type = "original"
rgb_to_grey = "stdgreyconv"

  ## model directory
model_dir = os.path.join(base_dir, "output")
  ## where csv -- metrics will be saved
output_path = os.path.join(comb_dir_new, "output")
if not os.path.exists(output_path):
    os.makedirs(output_path)
    print(f"output_dir produced at: {output_path}")


#   ## directories for intermediate rotated/cropped full fish images
stitched_10x_dir = os.path.join(base_dir, 'keyence_comb_temp')
chem_screen_dir = os.path.join(base_dir, 'chem_screen_comb_temp')


names = ["train", "test", "validation"]
ph = int(96) ## at least this large
cfd = int(640)
# for n in names:
#     print(f"Processing: {n}")
#     print(f"Input patch_height={ph}, cht_final_dim={cfd}")
#     ph, cfd, _ = cht_proc.dir_image_proc_cht(root_dir=os.path.join(stitched_10x_dir, "full_img_split", n),
#                                                    cht_train_dir = os.path.join(stitched_10x_dir, "crop_and_rotated_small", n),
#                                                    patch_dir =  os.path.join(stitched_10x_dir, "patches_small", n),
#                                                    patch_height = ph,
#                                                    cht_final_dim = cfd,
#                                                    print_img = True,
#                                                    rotation_marigin = None,
#                                                    create_weight_maps = True)

new_model_path = unf.train_unet(root_dir = os.path.join(stitched_10x_dir, "patches_small"),
                   model_path = model_dir,
                   output_path = output_path,
                   aug_type=aug_type,
                   rgb_to_grey=rgb_to_grey,
                   train_aug_multiply = 5,
                   batch_size = 16,
                   learning_rate = 3e-4,
                   epochs = 100,
                   fract_cell_threshold=0.7,
                   needs_interpol = False,
                   mask_type = "hspc",
                   weighted_BCEWithLogitsLoss = False,
                   starting_model = None,
                   number_non_improve = 10)

print(f"Model saved at {new_model_path}")

# if not os.path.exists(new_model_path):
#   new_model_path = os.path.expanduser(new_model_path)
# 
# assert os.path.exists(new_model_path), f"saved model path does not exist: {new_model_path}"
# 
# nm_basename = os.path.basename(new_model_path)  
# json_name = re.sub(r'^best_(.*)_ckpt\.pth$', r'\1.json', nm_basename)
# json_full_path = os.path.join(os.path.dirname(new_model_path), json_name)
# assert os.path.exists(json_full_path), f"saved model .json does not exist: {json_full_path}"
# 
# with open(json_full_path, 'r') as jsonf:
#       nm_dict = json.load(jsonf)
# 
# cp_thresh = [float(nm_dict["best_threshold"])]
# 
# unf.run_unet(model_path = new_model_path,
#               root_dir = os.path.join(base_path, "patches_small", "validation"),
#               output_path = output_path,
#               aug_type = aug_type,
#               rgb_to_grey=rgb_to_grey,
#               batch_size = 32,
#               fract_cell_threshold = 0.7,
#               mask_type="hspc",
#               implementation="Unet",
#               save_prob_maps=True)  
# 
# cht_proc.assemble_probs_per_dir(image_dir =  os.path.join(base_path, "crop_and_rotated_small", "validation"), 
#                                 patch_dir =  os.path.join(base_path, "patches_small", "validation"), 
#                                 cht_final_dim = cfd,
#                                 validation = True,
#                                 cellprob_thresholds = np.arange(0.20, 0.95, 0.05).tolist(),
#                                 thesholds = np.arange(0.20, 0.95, 0.05).tolist(),
#                                 target_sub_dir = "small_patch_rerun"
#                                 )
