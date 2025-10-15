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
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter import a06_deployed_loops as unf

base_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images")
comb_dir_new = os.path.join(base_dir, 'comb_cs_stch')
comb_dir_new_train = os.path.join(comb_dir_new, 'train')
comb_dir_new_test = os.path.join(comb_dir_new, 'test')

if not os.path.exists(comb_dir_new_train):
    os.makedirs(comb_dir_new_train)
if not os.path.exists(comb_dir_new_test):
    os.makedirs(comb_dir_new_test)

  ## model directory
model_dir = os.path.join(base_dir, "output")
  ## where csv -- metrics will be saved
output_path = os.path.join(base_dir, "ouput")

  ## directories for ground truth labels
stitched_10x_gt_masks = os.path.join(base_dir, 'tail_image_annotations')
chem_screen_gt_masks = os.path.join(base_dir, 'all_chemscreen_imgs')

  ## directories for intermediate rotated/cropped full fish images
stitched_10x_dir = os.path.join(base_dir, 'keyence_comb_temp')
chem_screen_dir = os.path.join(base_dir, 'chem_screen_comb_temp')

utils.copy_new_dir(chem_screen_gt_masks, chem_screen_dir, needed_exts = ("_seg.npy", ".json"))
utils.copy_new_dir(stitched_10x_gt_masks, stitched_10x_dir, needed_exts = ("_seg.npy", ".json"))

  ## creating overlapping CHT patches in patch_dir
ph, cht_final_dim, _ = cht_proc.dir_image_proc_cht(root_dir = chem_screen_dir,
                                                cht_train_dir = os.path.join(chem_screen_dir, "crop_and_rotated"),
                                                patch_dir = os.path.join(chem_screen_dir, "patches"),
                                                cht_final_dim = None,
                                                patch_height = None,
                                                print_img = False,
                                                create_weight_maps = True,
                                                rotation_marigin = None)
   ## using that found patch height to create patches on stitched images
ph, cht_final_dim, _ = cht_proc.dir_image_proc_cht(root_dir = stitched_10x_dir,
                                                cht_train_dir = os.path.join(stitched_10x_dir, "crop_and_rotated"),
                                                patch_dir = os.path.join(stitched_10x_dir, "patches"),
                                                cht_final_dim = None,
                                                patch_height = ph,
                                                print_img = False,
                                                create_weight_maps = True,
                                                rotation_marigin = None)
print(f"cht final dim for keyence directory is  {cht_final_dim}")

prp.png_train_test_part(os.path.join(stitched_10x_dir, "patches"), os.path.join(stitched_10x_dir, "patches_split"), perc_test = 0.2)
prp.png_train_test_part(os.path.join(chem_screen_dir, "patches"), os.path.join(chem_screen_dir, "patches_split"), perc_test = 0.2)

 ## model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
 ## where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
 
shutil.copytree(os.path.join(stitched_10x_dir, "patches_split", 'train'), comb_dir_new_train, dirs_exist_ok=True)
shutil.copytree(os.path.join(stitched_10x_dir, "patches_split", 'test'), comb_dir_new_test, dirs_exist_ok=True)
shutil.copytree(os.path.join(chem_screen_dir, "patches_split", 'train'), comb_dir_new_train, dirs_exist_ok=True)
shutil.copytree(os.path.join(chem_screen_dir, "patches_split", 'test'), comb_dir_new_test, dirs_exist_ok=True)

tenx_model_path = unf.train_unet(root_dir = comb_dir_new,
                   model_path = model_dir,
                   output_path = output_path,
                   aug_type='original',
                   rgb_to_grey='',
                   train_aug_multiply = 5,
                   batch_size = 32,
                   learning_rate = 3e-4,
                   epochs = 100,
                   fract_cell_threshold=0.7,
                   needs_interpol = False,
                   mask_type = "hspc",
                   weighted_BCEWithLogitsLoss = True,
                   starting_model = None,
                   number_non_improve = 20)

