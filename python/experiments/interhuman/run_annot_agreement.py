import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
SRC_PATH = CURRENT_DIR.parent / "src"
sys.path.insert(0, str(SRC_PATH))

from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter import a06_deployed_loops as unf

chem_screen_roi_dir = ("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/second_annot_images/AC_annotated_10122024_20x_counted")
chem_screen_root_dir = ("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_images/10_12_2024")

utils.compute_annot_agreement_hungarian(roi_dir = chem_screen_roi_dir,
                                  root_dir = chem_screen_root_dir,
                                  simp_npy = False,
                                  name_of_annotator = "annika_chemscreen",
                                  print_overlap_img = True,
                                  min_pos_dis = 3)
                                  
keyence_roi_dir = ("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/second_annot_images/AC_annotated_06172024")
keyence_root_dir = ("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024")

utils.compute_annot_agreement_hungarian(roi_dir = keyence_roi_dir,
                                  root_dir = keyence_root_dir,
                                  simp_npy = False,
                                  name_of_annotator = "annika_keyence",
                                  print_overlap_img = True,
                                  min_pos_dis = 3)
