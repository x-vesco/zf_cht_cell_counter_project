import sys
import os
import copy 
import shutil
from pathlib import Path
import numpy as np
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

base_path = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_split_test_probmap")

cht_proc.assemble_probs_per_dir(image_dir =  os.path.join(base_path, "crop_and_rotated", "test"), 
                                patch_dir =  os.path.join(base_path, "patches", "test"), 
                                cht_final_dim = 590,
                                validation = True,
                                cellprob_thresholds = [0.50],
                                thesholds = np.arange(0.20, 0.95, 0.05).tolist()
                                )

