"""
Creating directories for generalist model training
"""
from pathlib import Path
import numpy as np

## importing from our own module
from zf_cht_cell_counter.preproc.splitting import png_train_test_part
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import copy_new_dir

BASE_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images").expanduser()

CHEM_SCREEN_GT_MASKS = BASE_DIR / "combined_dirs" / "chem_screen_upd"
CHEM_SCREEN_DIR = BASE_DIR / "found_model_comparision" / "generalist_sweep_gt" / "chem_screen"

KEYENCE_GT_MASKS = BASE_DIR / "keyence_mip_images"
KEYENCE_DIR = BASE_DIR / "found_model_comparision" / "generalist_sweep_gt" / "keyence"

copy_new_dir(
    str(CHEM_SCREEN_GT_MASKS),
    str(CHEM_SCREEN_DIR),
    needed_exts=("_seg.npy", ".json"),
)

png_train_test_part(
    str(CHEM_SCREEN_DIR),
    str(CHEM_SCREEN_DIR / "full_img_split"),
    perc_test=0.1,
    perc_val=0.1,
)

copy_new_dir(
    str(KEYENCE_GT_MASKS),
    str(KEYENCE_DIR),
    needed_exts=("_seg.npy", ".json"),
)

png_train_test_part(
    str(KEYENCE_DIR),
    str(KEYENCE_DIR / "full_img_split"),
    perc_test=0.1,
    perc_val=0.1,
)
