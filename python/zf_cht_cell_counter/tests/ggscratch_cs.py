import sys
import os
import copy 
import shutil 

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
sys.path.insert(0, src_path)

# importing modules
from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a02_dataset_transformations as tfm
from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc
from zf_cht_cell_counter import a06_deployed_loops as unf


cht_model_path = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth")
hspc_model_path = "/workspace/ai_imaging_models/models/stdgreyconv_original_08_05_2025_chem_screen_weight_ckpt.pth"
root_dir = "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_cht_training/large_imgs_split/val_clean"

## creates _mask.png 
unf.run_unet(model_path = cht_model_path,
              root_dir = root_dir,
              output_path = root_dir,
              aug_type = 'original',
              rgb_to_grey='stdgreyconv',
              batch_size = 2,
              fract_cell_threshold = 0.7,
              mask_type = "tail",
              implementation = "Unet",
              save_prob_maps = False,
              cellprob_threshold = 0.80)

ph, cfd< _ = cht_proc.dir_image_proc_cht(root_dir =  root_dir,
                                      cht_train_dir = os.path.join(root_dir, "crop_and_rotated"),
                                      patch_dir =  os.path.join(root_dir, "patches"),
                                      patch_height = 128,
                                      cht_final_dim = 1286,
                                      print_img = False)
              
## creates _probs.npy 
unf.run_unet(model_path = hspc_model_path,
              root_dir = os.path.join(root_dir, "patches"),
              output_path = root_dir,
              aug_type = 'original',
              rgb_to_grey='stdgreyconv',
              batch_size = 2,
              fract_cell_threshold = 0.80,
              mask_type = "hspc",
              implementation = "Unet",
              save_prob_maps = True,
              cellprob_threshold = [0.5])
              
cht_proc.assemble_probs_per_dir(image_dir = os.path.join(root_dir, "crop_and_rotated"), 
                                patch_dir = os.path.join(root_dir, "patches"), 
                                cht_final_dim = 1286,
                                validation = False)
