"""
Grid search training loop for chem screen CHT segmentation.
"""
import gc
import torch
from pathlib import Path
import numpy as np

## importing from our own module
from zf_cht_cell_counter.preproc.splitting import png_train_test_part
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import copy_new_dir
from zf_cht_cell_counter.deployed_loops.train import train_unet
from zf_cht_cell_counter.deployed_loops.run import test_unet

def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

### HYPERPARAMETERS
PERC_TEST=0.1
PERC_VAL=0.1
CUTOFF=2048
NUMBER_NON_IMPROVE=10
FT_NUMBER_NON_IMPROVE=5
FRACT_CELL_THRESHOLD=0.7
BATCH_SIZE=4
ARCH="Unet"
W_BCE=True
TRAIN_AUG_MULTIPLY=3

BASE_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images").expanduser()
OUTPUT_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output").expanduser()

CHEM_SCREEN_GT_MASKS = BASE_DIR / "combined_dirs" / "chem_screen_upd"
CHEM_SCREEN_DIR = BASE_DIR / "custom_training_loop"  / "aug_lr_cs_loop"

MODEL_DIR = CHEM_SCREEN_DIR / "output"
OUTPUT_PATH = OUTPUT_DIR / "aug_lr_cs_loop"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

AUG_TYPE_LIST = ["original", "original_rotation", "normalize_original"]
RGB_TO_GREY_LIST = ["pick_red", "stdgreyconv"]
LR_LIST = {
    "low":  {"train": 3e-5, "finetune": 1e-5},
    "med":  {"train": 1e-4, "finetune": 3e-5},
    "high": {"train": 3e-4, "finetune": 5e-5},
}
  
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
    max_dim=2048,
)


large_dir = CHEM_SCREEN_DIR / "full_img_split" / "large_imgs"
has_large = large_dir.is_dir() and any(large_dir.glob("*.png"))

if has_large:
    ## now fine-tune 2048 max model to focus on larger images
    png_train_test_part(str(CHEM_SCREEN_DIR / "full_img_split" / "large_imgs"),
                        str(CHEM_SCREEN_DIR / "large_img_split"),
                        perc_test = PERC_TEST,
                        perc_val = PERC_VAL,
                        max_dim = None)

## grid search
for aug_type in AUG_TYPE_LIST:
    for rgb_to_grey in RGB_TO_GREY_LIST:
        for band, lrs in LR_LIST.items():
            train_lr = lrs["train"]
            ft_lr = lrs["finetune"]
            run_tag = f"{aug_type}__{rgb_to_grey}__lr{train_lr:g}"
            print("\n" + "=" * 90)
            print(f"RUN: {run_tag}")
            print("=" * 90)

            train_model_dir = MODEL_DIR / run_tag / "full_img_split"
            train_model_dir.mkdir(parents=True, exist_ok=True)
            ft_model_dir = MODEL_DIR / run_tag / "large_img_split"
            ft_model_dir.mkdir(parents=True, exist_ok=True)

            train_output_path = OUTPUT_PATH / run_tag / "full_img_split"
            train_output_path.mkdir(parents=True, exist_ok=True)
            ft_output_path = OUTPUT_PATH / run_tag / "large_img_split"
            ft_output_path.mkdir(parents=True, exist_ok=True)

            retrained_cht_model_path = train_unet(
                root_dir=str(CHEM_SCREEN_DIR / "full_img_split"),
                model_path=str(train_model_dir),
                output_path=str(train_output_path),
                aug_type=aug_type,
                rgb_to_grey=rgb_to_grey,
                train_aug_multiply=TRAIN_AUG_MULTIPLY,
                batch_size=BATCH_SIZE,
                learning_rate=train_lr,
                epochs=500,
                fract_cell_threshold=FRACT_CELL_THRESHOLD,
                needs_interpol=False,
                mask_type="tail",
                implementation=ARCH,
                weighted_BCEWithLogitsLoss=W_BCE,
                starting_model=None,
                number_non_improve=NUMBER_NON_IMPROVE,
                nd2_chan=None,
                nd2_rgb_index=None,
            )
            print(f"Saved model: {retrained_cht_model_path}")

            best_t = test_unet(
                model_path=retrained_cht_model_path,
                root_dir=str(CHEM_SCREEN_DIR / "full_img_split"),
                output_path=str(train_output_path),
                aug_type=aug_type,
                rgb_to_grey=rgb_to_grey,
                batch_size=BATCH_SIZE,
                mask_type="tail",
                implementation=ARCH,
                cellprob_thresholds=np.arange(0.2, 0.95, 0.05).tolist(),
                post_proc_rescale=None,
            )
            print(f"Test best threshold (full_img_split): {best_t}")

            if has_large:
                retrained_large_cht_model_path=train_unet(root_dir =  str(CHEM_SCREEN_DIR / "large_img_split"),
                                                                      model_path=str(ft_model_dir),
                                                                      output_path=str(ft_output_path),
                                                                      aug_type=aug_type,
                                                                      rgb_to_grey=rgb_to_grey,
                                                                      train_aug_multiply=TRAIN_AUG_MULTIPLY,
                                                                      batch_size=(BATCH_SIZE//2),
                                                                      learning_rate=ft_lr,
                                                                      epochs=500,
                                                                      fract_cell_threshold=FRACT_CELL_THRESHOLD,
                                                                      needs_interpol=False,
                                                                      mask_type="tail",
                                                                      implementation=ARCH,
                                                                      weighted_BCEWithLogitsLoss=W_BCE,
                                                                      starting_model=retrained_cht_model_path,
                                                                      number_non_improve=FT_NUMBER_NON_IMPROVE,
                                                                      nd2_chan=None,
                                                                      nd2_rgb_index=None,
                                                                  )
                ft_best_t = test_unet(
                    root_dir =  str(CHEM_SCREEN_DIR / "large_img_split"),                  
                    model_path=retrained_large_cht_model_path,
                    output_path=str(ft_output_path),
                    aug_type=aug_type,
                    rgb_to_grey=rgb_to_grey,
                    batch_size=BATCH_SIZE,
                    mask_type="tail",
                    implementation=ARCH,
                    cellprob_thresholds=np.arange(0.2, 0.95, 0.05).tolist(),
                    validation=True,
                    post_proc_rescale=None,
                )
                print(f"Test best threshold (large_dir): {ft_best_t}")
                
                ## so we can run a consistent loop
                cleanup_cuda()
