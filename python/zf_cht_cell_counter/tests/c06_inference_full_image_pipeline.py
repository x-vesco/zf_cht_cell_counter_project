import sys
import os
import copy 

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
sys.path.insert(0, src_path)

# importing modules
from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a02_dataset_transformations as tfm
from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc
from zf_cht_cell_counter import a06_deployed_loops as unf


root_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/testing_cht_no_masks") 
model_path = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_30_2025_full_img_cs_patches_weight_ckpt.pth")

patch_height = 128
hspc_aug_type='original'
hspc_rgb_to_grey='stdgreyconv'
patch_height, cfd, _ = cht_proc.dir_image_proc_cht(root_dir = root_dir,
                            cht_train_dir = os.path.join(root_dir, "crop_and_rotated"),
                            patch_dir =  os.path.join(root_dir, "patches"),
                            patch_height = patch_height,
                            cht_final_dim = None,
                            print_img = True,
                            create_weight_maps = True,
                            rotation_marigin = None)

unf.run_unet(model_path = model_path,
              root_dir = os.path.join(root_dir, "patches"),
              output_path = root_dir,
              aug_type=hspc_aug_type,
              rgb_to_grey=hspc_rgb_to_grey,
              batch_size = 16,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "hspc",
              implementation = "Unet",
              save_prob_maps = True)

cht_proc.assemble_probs_per_dir(image_dir = os.path.join(root_dir, "crop_and_rotated"), 
                                patch_dir = os.path.join(root_dir, "patches"), 
                                cht_final_dim = cfd,
                                rgb_to_grey=hspc_rgb_to_grey,
                                validation = False)


