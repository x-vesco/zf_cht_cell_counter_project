import sys
import os
import math
from pathlib import Path
import gc
import torch

import numpy as np
from skimage.measure import regionprops

# prepend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, "..", "src"))
sys.path.insert(0, src_path)

from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter import a06_deployed_loops as unf


def preproc_patch_hspc_dir(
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

    inf_dir = base_inf_dir / img_type
    inf_dir.mkdir(parents=True, exist_ok=True)

    # copy only needed files
    utils.copy_new_dir(img_dir, inf_dir, needed_exts=("_seg.npy", ".json"))

    split_dir = inf_dir / "full_img_split"

    prp.png_train_test_part(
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
        patch_height_local, cht_final_dim_local, _ = cht_proc.dir_image_proc_cht(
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
    
    patch_dir = inf_dir / "patches"
    return patch_dir

BASE_INF_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/loss_fxn_comp").expanduser()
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
    
LOSS_OPTIONS = {
  "bce_no_cht": {
       "loss_function": "bce",
       "loss_cht_only": False, 
       "loss_weightmap_use": False
      },
  "bce_w_cht": {
       "loss_function": "bce",
       "loss_cht_only": True, 
       "loss_weightmap_use": False
      },
  "weighted_bce_w_cht": {
       "loss_function": "weighted_bce",
       "loss_cht_only": True, 
       "loss_weightmap_use": True
      },
  "weighted_bce_no_cht": {
       "loss_function": "weighted_bce",
       "loss_cht_only": False, 
       "loss_weightmap_use": True
      },      
  "soft_dice": {
     "loss_function": "soft_dice",
     "loss_cht_only": False, 
     "loss_weightmap_use": False
    },      
  "tversky": {
     "loss_function": "tversky",
     "loss_cht_only": False, 
     "loss_weightmap_use": False
    },      
  "dice_bce": {
     "loss_function": "dice_bce",
     "loss_cht_only": False, 
     "loss_weightmap_use": False
    },      
  }
  
HPM_DIR = {
    "architecture": "Unet",
    "aug_type": "original",
    "rgb_to_grey": "pick_red",
    "train_aug_multiply": 3,
    "epochs": 100,
    "fract_cell_threshold": 0.7,
    "needs_interpol": False,
    "mask_type": "hspc",
    "weighted_BCEWithLogitsLoss": False,
    "starting_model": None,
    "number_non_improve": 25,
    "nd2_chan": None,
    "nd2_rgb_index": None,
    "perc_test": 0.2,
    "perc_val": 0.1
    }

LR_LOOPED = [5e-4, 1e-3]

for img_type, type_dict in DIR_DICT.items():
    patch_dir = preproc_patch_hspc_dir(
        img_dir=type_dict["path"],
        base_inf_dir=BASE_INF_DIR,
        img_type=img_type,
        aug_type=HPM_DIR["aug_type"],
        rgb_to_grey=HPM_DIR["rgb_to_grey"],
        perc_test=HPM_DIR["perc_test"],
        perc_val=HPM_DIR["perc_val"],
        cutoff=type_dict["cutoff"],
    )

    for lr in LR_LOOPED:
        for loss_fxn_name, loss_dict in LOSS_OPTIONS.items():
            opt_pth = BASE_OUTPUT_DIR / img_type /  f"{loss_fxn_name}__{lr}"
            opt_pth.mkdir(parents=True, exist_ok=True)

            base_kwargs = dict(
                root_dir=str(patch_dir),
                model_path=str(opt_pth),
                output_path=str(opt_pth),
                aug_type=HPM_DIR["aug_type"],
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
                loss_function = loss_dict["loss_function"],
                loss_cht_only = loss_dict["loss_cht_only"],
                loss_weightmap_use = loss_dict["loss_weightmap_use"]
                )

            try:
                unf.train_unet(**base_kwargs)
                print(f"[OK] {img_type} {loss_fxn_name} lr={lr:g}")
            
            except torch.cuda.OutOfMemoryError as e:
                print(f"[OOM] {img_type} {loss_fxn_name} lr={lr:g}: {e}")
                # cleanup
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            
            except RuntimeError as e:
                msg = str(e).lower()
                if "out of memory" in msg or "cuda error" in msg or "cudnn" in msg:
                    print(f"[CUDA RuntimeError] {img_type} {loss_fxn_name} lr={lr:g}: {e}")
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                raise
            
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
