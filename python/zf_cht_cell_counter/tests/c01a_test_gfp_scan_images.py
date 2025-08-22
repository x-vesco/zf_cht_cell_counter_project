import sys
import os
import copy 
import numpy as np

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
sys.path.insert(0, src_path)

# importing modules
from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a02_dataset_transformations as tfm
from zf_cht_cell_counter import a06_deployed_loops as unf


# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
split_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir')
model_path = '/workspace/ai_imaging_models/models/keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth'

unf.test_unet(model_path = model_path,
              root_dir = split_dir,  
              output_path = output_path,
              aug_type = 'original',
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

