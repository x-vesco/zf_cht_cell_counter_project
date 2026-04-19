import sys
from pathlib import Path
from zf_cht_cell_counter.eval.annotator_agreement import compute_annot_agreement_two_seg_dirs

SHR_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits").expanduser().resolve()
ANK_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/second_annot_images/new_validation_splits_april").expanduser().resolve()
SAVE_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/interhuman_agreement").expanduser().resolve()
splits = ["keyence", "chem_screen"]

for s in splits:
    compute_annot_agreement_two_seg_dirs(
        first_root_dir= SHR_DIR / s / "all_img_split" / "validation" ,
        second_root_dir= ANK_DIR / s ,
        first_annotator_name="konur",
        second_annotator_name="annika",
        threshold=0.5,
        save_dir= SAVE_DIR,
        img_type = s,
        first_suffix="_seg.npy",
        second_suffix="_seg.npy",
        second_prefix="relabel_",
        save_overlap_img=True
        )
