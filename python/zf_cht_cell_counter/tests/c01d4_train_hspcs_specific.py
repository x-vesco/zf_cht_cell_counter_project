import sys
import os
import copy 
import shutil
from pathlib import Path
import numpy as np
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

#   ## directories for ground truth labels
# stitched_10x_gt_masks = os.path.join(base_dir, 'tail_image_annotations')
# chem_screen_gt_masks = os.path.join(base_dir, 'all_chemscreen_imgs')

#   ## directories for intermediate rotated/cropped full fish images
stitched_10x_dir = os.path.join(base_dir, 'keyence_comb_temp')
chem_screen_dir = os.path.join(base_dir, 'chem_screen_comb_temp')
# 
# utils.copy_new_dir(chem_screen_gt_masks, chem_screen_dir, needed_exts = ("_seg.npy", ".json"))
# utils.copy_new_dir(stitched_10x_gt_masks, stitched_10x_dir, needed_exts = ("_seg.npy", ".json"))
# 
# prp.png_train_test_part(chem_screen_dir, os.path.join(chem_screen_dir, "full_img_split"), perc_test = 0.1, perc_val = 0.1)
# prp.png_train_test_part(stitched_10x_dir, os.path.join(stitched_10x_dir, "full_img_split"), perc_test = 0.1, perc_val = 0.1)


cfd_by_dir = {}
ph = None
dirs = [chem_screen_dir, stitched_10x_dir]
names = ["train", "test", "validation"]

# for base_path in dirs:
#     cfd = None
#     for n in names:
#         dir_label = Path(base_path).name
#         print(f"Processing: {n}")
#         print(f"Input patch_height={ph}, cht_final_dim={cfd}")
#         ph, cfd, _ = cht_proc.dir_image_proc_cht(root_dir=os.path.join(base_path, "full_img_split", n),
#                                                        cht_train_dir = os.path.join(base_path, "crop_and_rotated", n),
#                                                        patch_dir =  os.path.join(base_path, "patches", n),
#                                                        patch_height = ph,
#                                                        cht_final_dim = cfd,
#                                                        print_img = True,
#                                                        rotation_marigin = None)
#         if dir_label not in cfd_by_dir and cfd is not None:
#             cfd_by_dir[dir_label] = cfd
#             print(f"[{dir_label}] established cfd = {cfd}")
# 
# ## iterate through subfiles
# subfiles = ["full_img_split", "crop_and_rotated", "patches"]
# for base_path in dirs:
#     for n in names:
#         for sub in subfiles:
#             shutil.copytree(os.path.join(base_path, sub, n), os.path.join(comb_dir_new, sub, n), dirs_exist_ok=True)


for base_path in dirs:
  
    cfd_by_dir["keyence_comb_temp"] = 640
    cfd_by_dir["chem_screen_comb_temp"] = 1286
    
    if base_path == stitched_10x_dir:
        new_model_path = unf.train_unet(root_dir = os.path.join(base_path, "patches"),
                           model_path = model_dir,
                           output_path = output_path,
                           aug_type=aug_type,
                           rgb_to_grey=rgb_to_grey,
                           train_aug_multiply = 5,
                           batch_size = 32,
                           learning_rate = 3e-5,
                           epochs = 100,
                           fract_cell_threshold=0.7,
                           needs_interpol = False,
                           mask_type = "hspc",
                           weighted_BCEWithLogitsLoss = True,
                           starting_model = None,
                           number_non_improve = 20)
    elif base_path == chem_screen_dir:
        new_model_path = os.path.join(output_path, "stdgreyconv_original_10_24_2025_patches_chem_screen_comb_temp_weight_hspc_ckpt.pth")
    
        print(f"Model saved at {new_model_path}")
    
        if not os.path.exists(new_model_path):
          new_model_path = os.path.expanduser(new_model_path)
    
    dir_label = Path(base_path).name  

    unf.run_unet(model_path = new_model_path,
                  root_dir = os.path.join(base_path, "patches", "validation"),
                  output_path = output_path,
                  aug_type = aug_type,
                  rgb_to_grey=rgb_to_grey,
                  batch_size = 32,
                  fract_cell_threshold = 0.7,
                  mask_type="hspc",
                  implementation="Unet",
                  save_prob_maps=True)  

    cfd = cfd_by_dir[dir_label]
    cht_proc.assemble_probs_per_dir(image_dir =  os.path.join(base_path, "crop_and_rotated", "validation"), 
                                    patch_dir =  os.path.join(base_path, "patches", "validation"), 
                                    cht_final_dim = cfd,
                                    validation = True,
                                    cellprob_thresholds = [0.5],
                                    thesholds = np.arange(0.20, 0.95, 0.05).tolist(),
                                    target_sub_dir = "specific"
                                    )
