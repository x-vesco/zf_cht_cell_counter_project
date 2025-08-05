import copy
import sys
import os
import shutil 

current_dir = os.path.dirname(__file__)
build_path = current_dir.replace(os.path.basename(current_dir), "build")
# prepend so it’s searched before everything else
sys.path.insert(0, build_path)

## loading in all functions to complete pipeline
import a01_img_mask_preproc as prp
import a02_dataset_transformations as tfm
import a03_cht_patch_proc as cht_proc
import a06_deployed_loops as unf

aug_type = "original"
rgb_to_grey = "stdgreyconv"

  ## model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

gt_masks = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root')
 
  ## base path -- where everything will delineate from 
base_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_training_imgs')

  ## where csv -- metrics will be saved
output_path = os.path.join(base_path, "output")
os.makedirs(output_path, exist_ok = True)

#  ## splitting early so validation images are "full-size images"
# prp.png_train_test_part(gt_masks,
#                       os.path.join(base_path, "full_img_split"),
#                       perc_test = 0.1,
#                       perc_val = 0.1)

 ## creating overlapping CHT patches in patch_dir
names = ["train", "test", "validation"]

# ph = None
# cfd = None 

# for n in names:
#     print(f"Processing: {n}")
#     print(f"Input patch_height={ph}, cht_final_dim={cfd}")
#     ph, cfd = cht_proc.dir_image_proc_cht(root_dir=os.path.join(base_path, "full_img_split", n),
#                                                    cht_train_dir = os.path.join(base_path, "crop_and_rotated", n),
#                                                    patch_dir =  os.path.join(base_path, "patches", n),
#                                                    patch_height = ph,
#                                                    cht_final_dim = cfd,
#                                                    print_img = False,
#                                                    rotation_marigin = None)

cfd = 1286
ph = 128

# new_model_path=unf.train_unet(root_dir = os.path.join(base_path, "patches"),
#                 model_path = model_dir,
#                 output_path = output_path,
#                 aug_type=aug_type,
#                 rgb_to_grey=rgb_to_grey,
#                 train_aug_multiply = 3,
#                 batch_size = 32,
#                 learning_rate = 3e-4,
#                 epochs = 100,
#                 fract_cell_threshold=0.7,
#                 needs_interpol = False,
#                 mask_type = "hspc",
#                 weighted_BCEWithLogitsLoss = True,
#                 starting_model = None,
#                 number_non_improve = 5)
                
print("Model saved at {new_model_path}")
# if not os.path.exists(new_model_path):
#   new_model_path = os.path.expanduser(new_model_path)

# unf.run_unet(model_path = new_model_path,
#               root_dir = os.path.join(base_path, "patches", "validation"),
#               output_path = os.path.join(base_path, "output"),
#               aug_type = aug_type,
#               rgb_to_grey=rgb_to_grey,
#               batch_size = 16,
#               fract_cell_threshold = 0.7,
#               needs_interpol = False,
#               mask_type = "hspc",
#               implementation = "Unet",
#               save_prob_maps = True)

cht_proc.assemble_probs_per_dir(image_dir =  os.path.join(base_path, "crop_and_rotated", "validation"), 
                                patch_dir =  os.path.join(base_path, "patches", "validation"), 
                                cht_final_dim = cfd,
                                validation = True)


