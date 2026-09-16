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
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.postproc.assemble import assemble_probs_per_dir

patches =  "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/chem_screen_validation_stardist/validation"
image_dir  = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/stdgreyconvXnormalize_originalX0.00003/crop_and_rotated/validation"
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
                                                      target_sub_dir = "stardist",
                                                      metric_save_name = "stardist",
                                                      cutoff = 641)
