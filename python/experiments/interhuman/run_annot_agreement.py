import sys
from pathlib import Path

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', '..', '..', 'zf_cht_cell_counter', 'src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.eval.annotator_agreement import compute_annot_agreement_hungarian

chem_screen_roi_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/second_annot_images/AC_annotated_10122024_20x_counted")
chem_screen_root_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_images/10_12_2024")
keyence_roi_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/second_annot_images/AC_annotated_06172024")
keyence_root_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024")

compute_annot_agreement_hungarian(roi_dir = chem_screen_roi_dir,
                                  root_dir = chem_screen_root_dir,
                                  simp_npy = False,
                                  name_of_annotator = "annika_chemscreen",
                                  print_overlap_img = True,
                                  min_pos_dis = 3)
                                  
compute_annot_agreement_hungarian(roi_dir = keyence_roi_dir,
                                  root_dir = keyence_root_dir,
                                  simp_npy = False,
                                  name_of_annotator = "annika_keyence",
                                  print_overlap_img = True,
                                  min_pos_dis = 3)
