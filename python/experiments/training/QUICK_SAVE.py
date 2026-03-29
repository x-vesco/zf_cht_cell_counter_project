from pathlib import Path
from shutil import copy2
import os
import json

BASE_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images").expanduser()

DIR_DICT = {
    "chem_screen": BASE_DIR / "combined_dirs" / "chem_screen_upd",
    "keyence": BASE_DIR / "keyence_mip_images",
}

DEST_ROOT = BASE_DIR / "shared_splits"

# --------------------------- hyperparams -------------------------------------
CUTOFF = 2048
AUG_TYPE = "original"
RGB_TO_GREY = "pick_red" 
PARTITIONS = ["train", "test", "validation"]

PERC_TEST = 0.1
PERC_VAL = 0.1
# -----------------------------------------------------------------------------

keyence_dict = {
    "crop_and_rotated_dir": str(BASE_DIR / "shared_splits"/ "keyence"),
    "patch_height": 64,
    "cht_final_dim": 640,
    "aug_type": str(AUG_TYPE),
    "rgb_to_grey": str(RGB_TO_GREY),
    "cutoff": None
}
keyence_json_path = BASE_DIR / "shared_splits"/ "keyence" / "geom_config.json"
with open(keyence_json_path, "w", encoding="utf-8") as f:
    json.dump(keyence_dict, f, indent=2, ensure_ascii=False)
    
chem_screen_dict = {
    "crop_and_rotated_dir": str(BASE_DIR / "shared_splits"/ "chem_screen"),
    "patch_height": 128,
    "cht_final_dim": 1286,
    "aug_type": str(AUG_TYPE),
    "rgb_to_grey": str(RGB_TO_GREY),
    "stitch_cutoff": None,
    "split_cutoff": 2048, 
}



chem_screen_json_path = BASE_DIR / "shared_splits"/ "chem_screen" / "geom_config.json"
with open(chem_screen_json_path, "w", encoding="utf-8") as f:
    json.dump(chem_screen_dict, f, indent=2, ensure_ascii=False)


combined_dict = {
    "crop_and_rotated_dir": str(BASE_DIR / "shared_splits"/ "chem_screen"),
    "patch_height": 128,
    "cht_final_dim": (640, 1286),
    "aug_type": str(AUG_TYPE),
    "rgb_to_grey": str(RGB_TO_GREY),
    "stitch_cutoff": 641,
    "split_cutoff": None, ## not needed  -- will not train on
}

combined_json_path = BASE_DIR / "shared_splits"/ "combined" / "geom_config.json"
with open(combined_json_path, "w", encoding="utf-8") as f:
    json.dump(combined_dict, f, indent=2, ensure_ascii=False)
    
## for a test case to see if annot_agree_create works
TEST_DIRR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/fullimg_keyence").expanduser()

test_keyence_config = {
    "crop_and_rotated_dir": str(TEST_DIRR / "crop_and_rotated"),
    "patch_height": 48,
    "cht_final_dim": 640,
    "aug_type": str(AUG_TYPE),
    "rgb_to_grey": str(RGB_TO_GREY),
    "stitch_cutoff": None,
    "split_cutoff": None, 
}

geom_config_path = TEST_DIRR / "geom_config.json"

with open(geom_config_path, "w", encoding="utf-8") as t:
    json.dump(test_keyence_config, t, indent=2, ensure_ascii=False)
    
