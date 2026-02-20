import sys
import os
import shutil
from pathlib import Path
import numpy as np
import json
from typing import Tuple

## importing from our own module
from zf_cht_cell_counter.preproc.splitting import png_train_test_part
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import copy_new_dir
from zf_cht_cell_counter.training.weight_adj import make_and_save_weights
from zf_cht_cell_counter.deployed_loops.train import train_unet
from zf_cht_cell_counter.deployed_loops.run import run_unet
from zf_cht_cell_counter.postproc.assemble import assemble_probs_per_dir


def load_best_threshold_from_json(
    model_path: str,
    default_cp: float = 0.5,
    default_med_cell_area: float = 9.0,
    default_ninety_five_perc_area: float = 15.0
) -> Tuple[float, float, float]:

    model_path = os.path.expanduser(str(model_path))
    json_path = model_path.replace("_ckpt.pth", ".json")

    if not os.path.exists(json_path):
        return float(default_cp), float(default_med_cell_area), float(default_ninety_five_perc_area)

    with open(json_path, "r") as f:
        meta = json.load(f)

    bt = meta.get("best_threshold", None)
    mca = meta.get("med_cell_area", None)
    p95 = meta.get("ninety_five_perc_area", None)

    return_bt = float(default_cp) if bt is None else float(bt)
    return_mca = float(default_med_cell_area) if mca is None else float(mca)
    return_p95 = float(default_ninety_five_perc_area) if p95 is None else float(p95)

    return return_bt, return_mca, return_p95

# -----------------------------
# PATHS + TRAINING VARIABLES
# -----------------------------
base_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images")
comb_dir_new = os.path.join(base_dir, "comb_all_stch")
os.makedirs(comb_dir_new, exist_ok=True)

aug_type_list = ["normalize_original", "original", "hspcs"]
rgb_to_grey_list = ["stdgreyconv", "pick_red"]

model_dir = os.path.join(base_dir, "output")  # base model folder (we'll create per-run subfolders)

# per-run metrics / outputs will go here
output_path = os.path.join(comb_dir_new, "output")
os.makedirs(output_path, exist_ok=True)

# ground truth label sources
chem_screen_gt_masks = os.path.join(base_dir, "combined_dirs", "chem_screen_2026")
stitched_10x_gt_masks = os.path.join(base_dir, "keyence_mip_images")

# intermediate dirs
chem_screen_dir = os.path.join(base_dir, "temporary_combs", "chem_screen")
stitched_10x_dir = os.path.join(base_dir, "temporary_combs", "keyence")

dirs = [chem_screen_dir, stitched_10x_dir]
names = ["train", "test", "validation"]

# -----------------------------
# 1) COPY LABELS + SPLIT
# -----------------------------
opy_new_dir(chem_screen_gt_masks, chem_screen_dir, needed_exts=("_seg.npy", ".json"))
copy_new_dir(stitched_10x_gt_masks, stitched_10x_dir, needed_exts=("_seg.npy", ".json"))

png_train_test_part(
    chem_screen_dir,
    os.path.join(chem_screen_dir, "full_img_split"),
    perc_test=0.1,
    perc_val=0.1
)
png_train_test_part(
    stitched_10x_dir,
    os.path.join(stitched_10x_dir, "full_img_split"),
    perc_test=0.1,
    perc_val=0.1
)

# -----------------------------
# 2) CROP/ROTATE + PATCH (ONCE)
# -----------------------------
cfd_by_dir = {}
ph = None

for base_path in dirs:
    cfd = None
    dir_label = Path(base_path).name

    for n in names:
        print(f"Processing {dir_label}: {n}")
        print(f"Input patch_height={ph}, cht_final_dim={cfd}")

        ph, cfd, _ = dir_image_proc_cht(
            root_dir=os.path.join(base_path, "full_img_split", n),
            cht_train_dir=os.path.join(base_path, "crop_and_rotated", n),
            patch_dir=os.path.join(base_path, "patches", n),
            patch_height=ph,
            cht_final_dim=cfd,
            print_img=True,
            rotation_marigin=None
        )

    if cfd is not None:
        cfd_by_dir[dir_label] = cfd
        print(f"[{dir_label}] established cfd = {cfd}")

# -----------------------------
# 3) COMBINE DATASETS INTO comb_dir_new (ONCE)
# -----------------------------
subfiles = ["full_img_split", "crop_and_rotated", "patches"]
for base_path in dirs:
    for n in names:
        for sub in subfiles:
            shutil.copytree(
                os.path.join(base_path, sub, n),
                os.path.join(comb_dir_new, sub, n),
                dirs_exist_ok=True
            )

# -----------------------------
# 4) LOOP OVER AUG × GREY
# -----------------------------
for aug_type in aug_type_list:
    for rgb_to_grey in rgb_to_grey_list:

        run_tag = f"{aug_type}__{rgb_to_grey}"
        print("\n" + "=" * 90)
        print(f"RUN: {run_tag}")
        print("=" * 90)

        # make per-run dirs so nothing overwrites
        run_output_path = os.path.join(output_path, run_tag)
        os.makedirs(run_output_path, exist_ok=True)

        run_model_dir = os.path.join(model_dir, run_tag)
        os.makedirs(run_model_dir, exist_ok=True)

        # ---- TRAIN ----
        new_model_path = train_unet(
            root_dir=os.path.join(comb_dir_new, "patches"),
            model_path=run_model_dir,
            output_path=run_output_path,
            aug_type=aug_type,
            rgb_to_grey=rgb_to_grey,
            train_aug_multiply=3,
            batch_size=16,
            learning_rate=3e-4,
            epochs=100,
            fract_cell_threshold=0.7,
            needs_interpol=False,
            mask_type="hspc",
            weighted_BCEWithLogitsLoss=True,
            starting_model=None,
            number_non_improve=25
        )
        print(f"Model saved at {new_model_path}")
        if not os.path.exists(new_model_path):
            new_model_path = os.path.expanduser(new_model_path)
        
        bthresh, mca, p95 = load_best_threshold_from_json(new_model_path)    
        print(f"[{run_tag}] best_threshold={bthresh}  med_cell_area={mca}  p95={p95}")

        # ---- VALIDATE EACH ORIGINAL DATASET ----
        for base_path in dirs:
            dir_label = Path(base_path).name
            cfd = cfd_by_dir[dir_label]

            # run unet on validation patches
            run_unet(
                model_path=new_model_path,
                root_dir=os.path.join(base_path, "patches", "validation"),
                output_path=run_output_path,
                aug_type=aug_type,
                rgb_to_grey=rgb_to_grey,
                med_cell_area=mca,
                ninety_five_perc_area=p95,
                cellprob_threshold = bthresh,
                batch_size=16,
                fract_cell_threshold=0.7,
                mask_type="hspc",
                implementation="Unet",
                save_prob_maps=True
            )

            # assemble prob maps into full images
            assemble_probs_per_dir(
                image_dir=os.path.join(base_path, "crop_and_rotated", "validation"),
                patch_dir=os.path.join(base_path, "patches", "validation"),
                cht_final_dim=cfd,
                med_cell_area=mca,
                ninety_five_perc_area=p95,
                validation=True,
                cellprob_thresholds=[bthresh],
                thresholds=np.arange(0.20, 0.95, 0.05).tolist(),
                rgb_to_grey=rgb_to_grey
            )

            # save stitched output per run + per dataset
            shutil.copytree(
                os.path.join(base_path, "crop_and_rotated", "stitched"),
                os.path.join(comb_dir_new, "stitched", run_tag, dir_label),
                dirs_exist_ok=True
            )
            
