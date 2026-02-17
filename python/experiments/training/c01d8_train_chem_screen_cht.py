"""
Grid search training loop for chem screen CHT segmentation.
"""

import sys
from pathlib import Path

# prepend package src path
CURRENT_DIR = Path(__file__).resolve().parent
SRC_PATH = CURRENT_DIR.parent / "src"
sys.path.insert(0, str(SRC_PATH))

from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter import a06_deployed_loops as unf


## paths + training variables
BASE_DIR = Path(
    "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images"
).expanduser()

CHEM_SCREEN_GT_MASKS = BASE_DIR / "combined_dirs" / "chem_screen_2026"
CHEM_SCREEN_DIR = BASE_DIR / "temporary_test_dir" / "chem_screen_cht_loop"

# all run outputs/models are namespaced by run_tag under this folder
MODEL_DIR = CHEM_SCREEN_DIR / "output"
OUTPUT_PATH = CHEM_SCREEN_DIR / "output"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

AUG_TYPE_LIST = ["original_rotation", "original", "normalize_original"]
RGB_TO_GREY_LIST = ["stdgreyconv", "pick_red"]
LR_LIST = [3e-5, 1e-4]

# utils.copy_new_dir(
#     str(CHEM_SCREEN_GT_MASKS),
#     str(CHEM_SCREEN_DIR),
#     needed_exts=("_seg.npy", ".json"),
# )

# prp.png_train_test_part(
#     str(CHEM_SCREEN_DIR),
#     str(CHEM_SCREEN_DIR / "full_img_split"),
#     perc_test=0.1,
#     perc_val=0.1,
#     max_dim=2048,
# )

## grid search
for aug_type in AUG_TYPE_LIST:
    for rgb_to_grey in RGB_TO_GREY_LIST:
        for lr in LR_LIST:
            run_tag = f"{aug_type}__{rgb_to_grey}__lr{lr:g}"
            print("\n" + "=" * 90)
            print(f"RUN: {run_tag}")
            print("=" * 90)

            run_output_path = OUTPUT_PATH / run_tag
            run_output_path.mkdir(parents=True, exist_ok=True)

            run_model_dir = MODEL_DIR / run_tag
            run_model_dir.mkdir(parents=True, exist_ok=True)

            retrained_cht_model_path = unf.train_unet(
                root_dir=str(CHEM_SCREEN_DIR / "full_img_split"),
                model_path=str(run_model_dir),
                output_path=str(run_output_path),
                aug_type=aug_type,
                rgb_to_grey=rgb_to_grey,
                train_aug_multiply=3,
                batch_size=16,
                learning_rate=lr,
                epochs=100,
                fract_cell_threshold=0.7,
                needs_interpol=False,
                mask_type="tail",
                implementation="Unet",
                weighted_BCEWithLogitsLoss=True,
                starting_model=None,
                number_non_improve=10,
                nd2_chan=None,
                nd2_rgb_index=None,
            )

            print(f"Saved model: {retrained_cht_model_path}")
