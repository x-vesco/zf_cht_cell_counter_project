import sys
import os
import math
from pathlib import Path
import gc
import torch
import json
import numpy as np
from skimage.measure import regionprops

from zf_cht_cell_counter.preproc.splitting import png_train_test_part
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.postproc.assemble import assemble_probs_per_dir

from zf_cht_cell_counter.utils.file_io import copy_new_dir
from zf_cht_cell_counter.training.weight_adj import make_and_save_weights
from zf_cht_cell_counter.deployed_loops.train import train_unet
from zf_cht_cell_counter.deployed_loops.run import (
  run_unet, 
  test_unet
)

def preproc_norm_hspc_dir(
    *,
    img_dir: str | Path,
    base_inf_dir: str | Path,
    img_type: str,
    perc_test: float,
    perc_val: float,
    aug_type: str,
    rgb_to_grey: str,
    cutoff: int | None,
) -> Path:
    img_dir = Path(img_dir).expanduser().resolve()
    base_inf_dir = Path(base_inf_dir).expanduser().resolve()

    inf_dir = base_inf_dir / img_type / aug_type
    inf_dir.mkdir(parents=True, exist_ok=True)

    # copy only needed files
    copy_new_dir(img_dir, inf_dir, needed_exts=("_seg.npy", ".json"))

    split_dir = inf_dir / "full_img_split"

    png_train_test_part(
        inf_dir,
        split_dir,
        perc_test=perc_test,
        perc_val=perc_val,
        max_dim=cutoff,
        nd2_chan=None,
    )

    # make weights for each split
    patch_height_local = None
    cht_final_dim_local = None
    for t in ["train", "test", "validation"]:
        patch_height_local, cht_final_dim_local, _ = dir_image_proc_cht(
            root_dir=inf_dir / "full_img_split" / t,
            cht_train_dir=inf_dir / "crop_and_rotated" / t,
            patch_dir=inf_dir / "patches" / t,
            patch_height=patch_height_local,
            cht_final_dim=cht_final_dim_local,
            print_img=False,
            rotation_marigin=None,
            aug_type=aug_type,
            rgb_to_grey=rgb_to_grey
        )
        print(f"Created {t} HSPC image directory")

    return inf_dir, cht_final_dim_local

BASE_INF_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/global_normalize_comp").expanduser()
BASE_OUTPUT_DIR = BASE_INF_DIR / "output"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DIR_DICT = {
    "keyence": {
       "path": Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images").expanduser(),
       "cutoff": 641,
       "batch_size": 32
       },
    "chemscreen": {
       "path": Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_2026").expanduser(),
       "cutoff": 3017,
       "batch_size": 32
       }
    }

AUG_OPT = ("normalize_original_global", "normalize_original")

HPM_DIR = {
    "architecture": "Unet",
    "rgb_to_grey": "pick_red",
    "train_aug_multiply": 3,
    "epochs": 100,
    "fract_cell_threshold": 0.7,
    "needs_interpol": False,
    "mask_type": "hspc",
    "weighted_BCEWithLogitsLoss": True,
    "starting_model": None,
    "number_non_improve": 25,
    "nd2_chan": None,
    "nd2_rgb_index": None,
    "perc_test": 0.1,
    "perc_val": 0.1,
    "loss_function": "weighted_bce",
    "loss_cht_only": True,
    "loss_weightmap_use": True
    }

LR_LOOPED = [5e-4, 1e-3]

for img_type, type_dict in DIR_DICT.items():
    for aug_type in AUG_OPT:

        inf_dir, cht_dim = preproc_norm_hspc_dir(
                                      img_dir=type_dict["path"],
                                      base_inf_dir=BASE_INF_DIR,
                                      img_type=img_type,
                                      aug_type=aug_type,
                                      rgb_to_grey=HPM_DIR["rgb_to_grey"],
                                      perc_test=HPM_DIR["perc_test"],
                                      perc_val=HPM_DIR["perc_val"],
                                      cutoff=type_dict["cutoff"],
        )

        batch_size = type_dict["batch_size"]

        for lr in LR_LOOPED:
                opt_pth = BASE_OUTPUT_DIR / img_type /  f"{aug_type}_{lr}"
                opt_pth.mkdir(parents=True, exist_ok=True)

                base_kwargs = dict(
                    root_dir=str(inf_dir / "patches"),
                    model_path=str(opt_pth),
                    output_path=str(opt_pth),
                    aug_type=aug_type,
                    rgb_to_grey=HPM_DIR["rgb_to_grey"],
                    train_aug_multiply=HPM_DIR["train_aug_multiply"],
                    learning_rate=lr,
                    epochs=HPM_DIR["epochs"],
                    fract_cell_threshold=HPM_DIR["fract_cell_threshold"],
                    needs_interpol=HPM_DIR["needs_interpol"],
                    mask_type=HPM_DIR["mask_type"],
                    implementation=HPM_DIR["architecture"],
                    weighted_BCEWithLogitsLoss=HPM_DIR["weighted_BCEWithLogitsLoss"],
                    starting_model=HPM_DIR["starting_model"],
                    number_non_improve=HPM_DIR["number_non_improve"],
                    post_proc_rescale=None,
                    nd2_chan=HPM_DIR["nd2_chan"],
                    nd2_rgb_index=HPM_DIR["nd2_rgb_index"],
                    ## the acutal changing things
                    loss_function = HPM_DIR["loss_function"],
                    loss_cht_only = HPM_DIR["loss_cht_only"],
                    loss_weightmap_use = HPM_DIR["loss_weightmap_use"]
                    )

                try:
                    model_pth = train_unet(**base_kwargs)
                    retrained_hspc_json_path = str(model_pth).replace("_ckpt.pth", ".json")
                    with open(retrained_hspc_json_path, "r") as f:
                        hspc_json_dict = json.load(f)
                        med_cell_area = hspc_json_dict["ninety_five_perc_area"]
                        ninety_five_perc_area = hspc_json_dict["med_cell_area"]

                    ## finding best HSPC threshold by IOU 0.5 F1
                    hspc_high_threshold = test_unet(model_path=model_pth,
                                                        root_dir=inf_dir / "patches",
                                                        output_path=opt_pth,
                                                        aug_type=aug_type,
                                                        rgb_to_grey=HPM_DIR["rgb_to_grey"],
                                                        batch_size=batch_size,
                                                        fract_cell_threshold=0.7,
                                                        med_cell_area=med_cell_area,
                                                        ninety_five_perc_area=ninety_five_perc_area,
                                                        needs_interpol=False,
                                                        mask_type="hspc",
                                                        weighted_BCEWithLogitsLoss=True,
                                                        implementation=HPM_DIR["architecture"],
                                                        save_prob_maps=True,
                                                        cellprob_thresholds=np.arange(0.2, 1.00, 0.05).round(2).tolist(),
                                                        validation=False,
                                                        nd2_chan=None,
                                                        nd2_rgb_index=None,
                                                        post_proc_rescale=None
                                                        )

                    print("Running full-image validation")
                    run_unet(model_path = model_pth,
                                  root_dir = inf_dir / "patches" / "validation",
                                  output_path = opt_pth,
                                  aug_type = aug_type,
                                  rgb_to_grey=HPM_DIR["rgb_to_grey"],
                                  batch_size=batch_size,
                                  med_cell_area=med_cell_area,
                                  ninety_five_perc_area=ninety_five_perc_area,
                                  fract_cell_threshold = 0.7,
                                  mask_type="hspc",
                                  implementation=HPM_DIR["architecture"],
                                  save_prob_maps=True, ## _probs.npy used in assembling
                                  post_proc_rescale=None)

                    validation_met_path = assemble_probs_per_dir( image_dir =  inf_dir / "crop_and_rotated" / "validation",
                                                                   patch_dir =  inf_dir / "patches" / "validation",
                                                                   cht_final_dim = cht_dim,
                                                                   target_dir = str(opt_pth / "stitched"),
                                                                   validation = True,
                                                                   cellprob_thresholds = [hspc_high_threshold], ## using best threshold found in test data
                                                                   med_cell_area = med_cell_area,
                                                                   ninety_five_perc_area = ninety_five_perc_area,
                                                                   rgb_to_grey = HPM_DIR["rgb_to_grey"],
                                                                   aug_type = aug_type
                                                                            )
                    print(f"[OK] {img_type} {aug_type} lr={lr:g}")

                except torch.cuda.OutOfMemoryError as e:
                    print(f"[OOM] {img_type} {aug_type} lr={lr:g}: {e}")
                    # cleanup
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

                except RuntimeError as e:
                    msg = str(e).lower()
                    if "out of memory" in msg or "cuda error" in msg or "cudnn" in msg:
                        print(f"[CUDA RuntimeError] {img_type} {aug_type} lr={lr:g}: {e}")
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    raise

                finally:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
