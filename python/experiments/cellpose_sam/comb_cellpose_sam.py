import argparse
from pathlib import Path
import sys 
import numpy as np
import copy 
import sys 
import shutil
from pathlib import Path
import pandas as pd 
import os

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)

from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc

patches =  "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root/patches/validation_cellpose_sam"
image_dir =  "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root/crop_and_rotated/validation"
patches  = Path(patches).expanduser().resolve()
image_dir  = Path(image_dir).expanduser().resolve()

full_cellcounts_csv = cht_proc.assemble_probs_per_dir(image_dir = image_dir, 
                                                      patch_dir = patches,
                                                      cht_final_dim = (640, 1286),
                                                      validation = True,
                                                      cellprob_thresholds = [0.5],
                                                      med_cell_area = None,
                                                      ninety_five_perc_area = None,
                                                      ext_interest =  "_inst.npy",
                                                      target_sub_dir = "cellpose_sam",
                                                      metric_save_name = "cellpose_sam",
                                                      cutoff = 641)
