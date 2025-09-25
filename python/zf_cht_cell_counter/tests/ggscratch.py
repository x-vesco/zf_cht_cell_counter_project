import os 
import copy
import sys 

current_dir = os.path.dirname(__file__)
build_path = current_dir.replace(os.path.basename(current_dir), "build")
# prepend so it’s searched before everything else
sys.path.insert(0, build_path)

## loading in all functions to complete pipeline
import a01_img_mask_preproc as prp
import a02_dataset_transformations as tfm
import a03_cht_patch_proc as cht_proc
import a06_deployed_loops as unf


cht_model_path = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_04_02_2025_ckpt.pth") 
hspc_model_path = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stdgreyconv_original_07_30_2025_full_img_stch_patches_weight_ckpt.pth")
root_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/testing_cht_stch")

## creates _mask.png 
unf.run_unet(model_path = cht_model_path,
              root_dir = root_dir,
              output_path = root_dir,
              aug_type = 'original',
              rgb_to_grey='stdgreyconv',
              batch_size = 2,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "tail",
              implementation = "Unet",
              save_prob_maps = False)
              
ph, cfd, _ = cht_proc.dir_image_proc_cht(root_dir =  root_dir,
                                      cht_train_dir = os.path.join(root_dir, "crop_and_rotated"),
                                      patch_dir =  os.path.join(root_dir, "patches"),
                                      patch_height = 96,
                                      cht_final_dim = 640,
                                      print_img = False)           
                                      
## creates _probs.npy 
unf.run_unet(model_path = hspc_model_path,
              root_dir = os.path.join(root_dir, "patches"),
              output_path = root_dir,
              aug_type = 'original',
              rgb_to_grey='stdgreyconv',
              batch_size = 2,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "hspc",
              implementation = "Unet",
              save_prob_maps = True)
              
cht_proc.assemble_probs_per_dir(image_dir = os.path.join(root_dir, "crop_and_rotated"), 
                                patch_dir = os.path.join(root_dir, "patches"), 
                                cht_final_dim = 640,
                                validation = False)
