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
import a06_deployed_loops as unf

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



