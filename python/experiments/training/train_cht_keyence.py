"""
Grid search training loop for keyence CHT segmentation.
"""

import gc
import torch
from pathlib import Path
import numpy as np

from zf_cht_cell_counter.preproc.splitting import png_train_test_part
from zf_cht_cell_counter.utils.file_io import copy_new_dir
from zf_cht_cell_counter.deployed_loops.train import train_unet
from zf_cht_cell_counter.deployed_loops.run import test_unet

def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


### HYPERPARAMETERS
PERC_TEST = 0.1
PERC_VAL = 0.1
CUTOFF = 2048
NUMBER_NON_IMPROVE = 10
FT_NUMBER_NON_IMPROVE = 5
FRACT_CELL_THRESHOLD = 0.7
BATCH_SIZE = 4
ARCH = "Unet"
W_BCE = True
TRAIN_AUG_MULTIPLY = 3

BASE_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images").expanduser()
OUTPUT_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output").expanduser()

KEYENCE_GT_DIR = BASE_DIR / "keyence_mip_images"
KEYENCE_DIR = BASE_DIR / "custom_training_loop" / "aug_lr_key_loop"

MODEL_DIR = KEYENCE_DIR / "output"
OUTPUT_PATH = OUTPUT_DIR / "aug_lr_key_loop"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

AUG_TYPE_LIST = ["original", "original_rotation", "normalize_original"]
RGB_TO_GREY_LIST = ["pick_red", "stdgreyconv"]
LR_LIST = {
    "low":  {"train": 3e-5, "finetune": 1e-5},
    "med":  {"train": 1e-4, "finetune": 3e-5},
    "high": {"train": 3e-4, "finetune": 5e-5},
}


def run_one_split(
    *,
    split_name: str,
    root_dir: Path,
    model_dir: Path,
    output_dir: Path,
    aug_type: str,
    rgb_to_grey: str,
    learning_rate: float,
    batch_size: int,
    number_non_improve: int,
    starting_model: str | None,
    validation: bool,
):
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = train_unet(
        root_dir=str(root_dir),
        model_path=str(model_dir),
        output_path=str(output_dir),
        aug_type=aug_type,
        rgb_to_grey=rgb_to_grey,
        train_aug_multiply=TRAIN_AUG_MULTIPLY,
        batch_size=batch_size,
        learning_rate=learning_rate,
        epochs=500,
        fract_cell_threshold=FRACT_CELL_THRESHOLD,
        needs_interpol=False,
        mask_type="tail",
        implementation=ARCH,
        weighted_BCEWithLogitsLoss=W_BCE,
        starting_model=starting_model,
        number_non_improve=number_non_improve,
        nd2_chan=None,
        nd2_rgb_index=None,
    )
    print(f"Saved model ({split_name}): {model_path}")

    best_t = test_unet(
        model_path=model_path,
        root_dir=str(root_dir),
        output_path=str(output_dir),
        aug_type=aug_type,
        rgb_to_grey=rgb_to_grey,
        batch_size=batch_size,
        mask_type="tail",
        implementation=ARCH,
        cellprob_thresholds=np.arange(0.2, 0.95, 0.05).tolist(),
        validation=validation,
        post_proc_rescale=None,
    )
    print(f"Test best threshold ({split_name}): {best_t}")

    cleanup_cuda()
    return model_path, best_t


def main():
    copy_new_dir(
        str(KEYENCE_GT_DIR),
        str(KEYENCE_DIR),
        needed_exts=("_seg.npy", ".json"),
    )

    png_train_test_part(
        str(KEYENCE_DIR),
        str(KEYENCE_DIR / "full_img_split"),
        perc_test=PERC_TEST,
        perc_val=PERC_VAL,
        max_dim=CUTOFF,
    )

    large_dir = KEYENCE_DIR / "full_img_split" / "large_imgs"
    has_large = large_dir.is_dir() and any(large_dir.glob("*.png"))

    if has_large:
        png_train_test_part(
            str(large_dir),
            str(KEYENCE_DIR / "large_img_split"),
            perc_test=PERC_TEST,
            perc_val=PERC_VAL,
            max_dim=None,
        )

    for aug_type in AUG_TYPE_LIST:
        for rgb_to_grey in RGB_TO_GREY_LIST:
            for band, lrs in LR_LIST.items():
                train_lr = lrs["train"]
                ft_lr = lrs["finetune"]
                run_tag = f"{aug_type}__{rgb_to_grey}__lr{train_lr:g}"

                print("\n" + "=" * 90)
                print(f"RUN: {run_tag}")
                print("=" * 90)

                split_jobs = [
                    dict(
                        split_name="full_img_split",
                        root_dir=KEYENCE_DIR / "full_img_split",
                        model_dir=MODEL_DIR / run_tag / "full_img_split",
                        output_dir=OUTPUT_PATH / run_tag / "full_img_split",
                        learning_rate=train_lr,
                        batch_size=BATCH_SIZE,
                        number_non_improve=NUMBER_NON_IMPROVE,
                        validation=False,
                    )
                ]

                if has_large:
                    split_jobs.append(
                        dict(
                            split_name="large_img_split",
                            root_dir=KEYENCE_DIR / "large_img_split",
                            model_dir=MODEL_DIR / run_tag / "large_img_split",
                            output_dir=OUTPUT_PATH / run_tag / "large_img_split",
                            learning_rate=ft_lr,
                            batch_size=max(1, BATCH_SIZE // 2),
                            number_non_improve=FT_NUMBER_NON_IMPROVE,
                            validation=True,
                        )
                    )

                prev_model_path = None

                for i, job in enumerate(split_jobs):
                    model_path, _ = run_one_split(
                        split_name=job["split_name"],
                        root_dir=job["root_dir"],
                        model_dir=job["model_dir"],
                        output_dir=job["output_dir"],
                        aug_type=aug_type,
                        rgb_to_grey=rgb_to_grey,
                        learning_rate=job["learning_rate"],
                        batch_size=job["batch_size"],
                        number_non_improve=job["number_non_improve"],
                        starting_model=None if i == 0 else prev_model_path,
                        validation=job["validation"],
                    )
                    prev_model_path = model_path


if __name__ == "__main__":
    main()
