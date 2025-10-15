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

  ## model directory
model_dir = os.path.join(base_dir, "output")
  ## where csv -- metrics will be saved
output_path = os.path.join(base_dir, "ouput")

tenx_model_path = unf.train_unet(root_dir = comb_dir_new,
                   model_path = model_dir,
                   output_path = output_path,
                   aug_type='original',
                   rgb_to_grey='stdgreyconv',
                   train_aug_multiply = 5,
                   batch_size = 16,
                   learning_rate = 3e-4,
                   epochs = 100,
                   fract_cell_threshold=0.7,
                   needs_interpol = False,
                   mask_type = "hspc",
                   weighted_BCEWithLogitsLoss = True,
                   starting_model = None,
                   number_non_improve = 20)

