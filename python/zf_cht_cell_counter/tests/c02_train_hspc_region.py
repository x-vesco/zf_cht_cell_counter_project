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
from zf_cht_cell_counter import a06_deployed_loops as unf

# model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# directory for chem_screen images
hspc_screen_root = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_images_rotated_padded_by_predictions')
hspc_screen_new_root = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/hspc_temp_train_test')

prp.png_train_test_part(hspc_screen_root, hspc_screen_new_root, perc_test = 0.2)

unf.train_unet(hspc_screen_new_root,
               model_dir,
               output_path,
               aug_type='original_hspcs',
               rgb_to_grey='rgb',
               train_aug_multiply = 5,
               batch_size = 8,
               learning_rate = 3e-4,
               epochs = 100,
               fract_cell_threshold=0.7,
               needs_interpol = False,
               mask_type="hspc",
               weighted_BCEWithLogitsLoss = True)



