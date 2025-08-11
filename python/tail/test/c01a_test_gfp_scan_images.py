import copy
import sys
import os
import numpy as np

current_dir = os.path.dirname(__file__)
build_path = current_dir.replace(os.path.basename(current_dir), "build")
# prepend so it’s searched before everything else
sys.path.insert(0, build_path)

## loading in all functions to complete pipeline
import a01_img_mask_preproc as prp
import a02_dataset_transformations as tfm
import a06_deployed_loops as unf

# root directory
root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations')
# model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
chem_screen_new_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_cht_training')
model_path = os.path.join(output_path, 'stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth')

unf.test_unet(model_path = model_path,
              root_dir = chem_screen_new_dir,  
              output_path = output_path,
              aug_type = 'flip_rotate',
              rgb_to_grey='stdgreyconv', 
              batch_size = 16,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "tail",
              weighted_BCEWithLogitsLoss = False, 
              implementation = "Unet", 
              save_prob_maps = False, 
              cellprob_thresholds = np.arange(0.2, 1.00, 0.05).round(2).tolist(),
              validation = False)

