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
from zf_cht_cell_counter import a06_deployed_loops as unf

comb_dir_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_stitched_10x_comb')
comb_dir_new_train = os.path.join(comb_dir_new, 'train')
comb_dir_new_test = os.path.join(comb_dir_new, 'test')

if not os.path.exists(comb_dir_new_train):
    os.makedirs(comb_dir_new_train)
if not os.path.exists(comb_dir_new_test):
    os.makedirs(comb_dir_new_test)

# model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

 ## directory for both train_test splits -- taken from c01c directory 
stitched_10x_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/stitched_10x_hspcs_patch_split')
chem_screen_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_hspcs_patch_split')

shutil.copytree(os.path.join(stitched_10x_new, 'train'), comb_dir_new_train, dirs_exist_ok=True)
shutil.copytree(os.path.join(stitched_10x_new, 'test'), comb_dir_new_test, dirs_exist_ok=True)
shutil.copytree(os.path.join(chem_screen_new, 'train'), comb_dir_new_train, dirs_exist_ok=True)
shutil.copytree(os.path.join(chem_screen_new, 'test'), comb_dir_new_test, dirs_exist_ok=True)


tenx_model_path = unf.train_unet(root_dir = comb_dir_new,
               model_path = model_dir,
               output_path = output_path,
               aug_type='original',
               rgb_to_grey='stdgreyconv',
               train_aug_multiply = 5,
               batch_size = 32,
               learning_rate = 3e-4,
               epochs = 100,
               fract_cell_threshold=0.7,
               needs_interpol = False,
               mask_type = "hspc",
               weighted_BCEWithLogitsLoss = True,
               starting_model = None,
               number_non_improve = 25,
               implementation = "small_UNet")

