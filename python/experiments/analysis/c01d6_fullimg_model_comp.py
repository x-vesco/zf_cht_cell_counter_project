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
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter import a06_deployed_loops as unf


def preproc_full_img_hspc_dir(
    *,
    img_dir: str | Path,
    base_inf_dir: str | Path,
    img_type: str,
    perc_test: float,
    perc_val: float,
    cutoff: int | None,
) -> Path:
    img_dir = Path(img_dir).expanduser().resolve()
    base_inf_dir = Path(base_inf_dir).expanduser().resolve()

    type_inf_dir = base_inf_dir / img_type
    type_inf_dir.mkdir(parents=True, exist_ok=True)

    # copy only needed files
    utils.copy_new_dir(img_dir, type_inf_dir, needed_exts=("_seg.npy", ".json"))

    inf_dir = type_inf_dir
    split_dir = type_inf_dir / "full_img_split"

    prp.png_train_test_part(
        inf_dir,
        split_dir,
        perc_test=perc_test,
        perc_val=perc_val,
        max_dim=cutoff,
        nd2_chan=None,
    )

    # compute train-derived params once
    train_dir = split_dir / "train"
    total_pos = 0
    total_neg = 0
    cell_areas: list[float] = []

    for f in train_dir.iterdir():
        if f.name.endswith("_seg.npy"):
            seg_obj = np.load(f, allow_pickle=True)
            # handle "dict stored in 0-d array"
            if isinstance(seg_obj, np.ndarray) and seg_obj.shape == ():
                seg_obj = seg_obj.item()
            mask = seg_obj["masks"] if isinstance(seg_obj, dict) else seg_obj

            total_pos += int(np.sum(mask > 0))
            total_neg += int(np.sum(mask == 0))

            # regionprops ignores background=0 by default if label_image uses 0 bg
            for rp in regionprops(mask):
                if rp.label != 0:
                    cell_areas.append(float(rp.area))

    if len(cell_areas) == 0:
        raise ValueError(f"No cell regions found in train split: {train_dir}")

    med_cell_area = float(np.median(cell_areas))
    total_pos = max(total_pos, 1)
    ratio = total_neg / total_pos
    chosen_weight = float(math.sqrt(max(ratio, 1e-12)))

    print(f"[{img_type}] train stats: median area={med_cell_area:.3f}")
    print(f"[{img_type}] chosen_weight={chosen_weight:.6f}")

    # make weights for each split
    for split_name in ["train", "test", "validation"]:
        process_dir = split_dir / split_name
        utils.make_and_save_weights(
            process_dir,
            sigma=med_cell_area,
            maximum=chosen_weight,
            print_img=False,
            cell_ext="_seg.npy",
            new_ext="_weight.npy",
        )

    return split_dir

## FROM CHATGPT
def train_with_fallback(
    *,
    train_fn,
    kwargs: dict,
    batch_size_candidates: list[int],
    model_name: str,
    img_type: str,
) -> None:
    last_err = None

    for bs in batch_size_candidates:
        try:
            k = dict(kwargs)
            k["batch_size"] = bs
            print(f"[{img_type} | {model_name}] trying batch_size={bs}")
            train_fn(**k)
            print(f"[{img_type} | {model_name}] success with batch_size={bs}")
            return

        except torch.cuda.OutOfMemoryError as e:
            last_err = e
            print(f"[{img_type} | {model_name}] OOM at batch_size={bs} -> retrying smaller")
            # cleanup between retries
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except RuntimeError as e:
            msg = str(e).lower()
            # some OOMs arrive as RuntimeError strings
            if "out of memory" in msg or "cuda error" in msg:
                last_err = e
                print(f"[{img_type} | {model_name}] RuntimeError(OOM-ish) at bs={bs} -> retrying smaller")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                # not an OOM => real bug, don't mask it
                raise

    # all candidates failed
    raise RuntimeError(
        f"[{img_type} | {model_name}] all batch sizes failed: {batch_size_candidates}"
    ) from last_err


BASE_INF_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/full_image_model_comp").expanduser()
BASE_OUTPUT_DIR = BASE_INF_DIR / "output"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DIR_DICT = {
    "keyence": Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images").expanduser(),
    "chemscreen": Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_2026").expanduser(),
}

CUTOFFS = {
  "keyence": 641,
  "chemscreen": 2049
}

BATCH_DIR = {
    "keyence": {
        "unet": 32,
        "small_unet": 48,
        "att_unet": 16,
        "r2unet": 16,
        "resunet18": 16,
    },
    "chemscreen": {
        "unet": 4,
        "small_unet": 6,
        "att_unet": 4,
        "r2unet": 2,
        "resunet18": 2,
    },
}

MODEL_RGB_GREY_DICT = {
    "unet": "pick_red",
    "small_unet": "pick_red",
    "att_unet": "pick_red",
    "r2unet": "pick_red",
    "resnet18_resunet": "rep_red",
}

HPM_DIR = {
    "aug_type": "original",
    "train_aug_multiply": 3,
    "learning_rate": 5e-4,
    "epochs": 5,
    "fract_cell_threshold": 0.7,
    "needs_interpol": False,
    "mask_type": "hspc",
    "weighted_BCEWithLogitsLoss": True,
    "starting_model": None,
    "number_non_improve": 25,
    "nd2_chan": None,
    "nd2_rgb_index": None,
    "perc_test": 0.2,
    "perc_val": 0.1
    }

for img_type, img_dir in DIR_DICT.items():
    split_dir = preproc_full_img_hspc_dir(
        img_dir=img_dir,
        base_inf_dir=BASE_INF_DIR,
        img_type=img_type,
        perc_test=HPM_DIR["perc_test"],
        perc_val=HPM_DIR["perc_val"],
        cutoff=CUTOFFS[img_type],
    )

    for model, batch_size in BATCH_DIR[img_type].items():
        
        ## TEMPORARY DUE TO NVML ISSUES DELETE LATER XAVIER
        if model == "resnet18_resunet":
            continue

        opt_pth = BASE_OUTPUT_DIR / img_type / model
        opt_pth.mkdir(parents=True, exist_ok=True)

        rgb_to_grey = MODEL_RGB_GREY_DICT[model]

        base_kwargs = dict(
            root_dir=str(split_dir),
            model_path=str(opt_pth),
            output_path=str(opt_pth),
            aug_type=HPM_DIR["aug_type"],
            rgb_to_grey=rgb_to_grey,
            train_aug_multiply=HPM_DIR["train_aug_multiply"],
            learning_rate=HPM_DIR["learning_rate"],
            epochs=HPM_DIR["epochs"],
            fract_cell_threshold=HPM_DIR["fract_cell_threshold"],
            needs_interpol=HPM_DIR["needs_interpol"],
            mask_type=HPM_DIR["mask_type"],
            implementation=model,
            weighted_BCEWithLogitsLoss=HPM_DIR["weighted_BCEWithLogitsLoss"],
            starting_model=HPM_DIR["starting_model"],
            number_non_improve=HPM_DIR["number_non_improve"],
            post_proc_rescale=None,
            nd2_chan=HPM_DIR["nd2_chan"],
            nd2_rgb_index=HPM_DIR["nd2_rgb_index"],
        )
        
        # step down from chosen batch_size
        start_bs = batch_size
        candidates = [start_bs, start_bs // 2, start_bs // 4, 1]
        candidates = [b for b in candidates if b >= 1]
        candidates = sorted(set(candidates), reverse=True)
        
        try:
            bs_used = train_with_fallback(
                train_fn=unf.train_unet,
                kwargs=base_kwargs,
                batch_size_candidates=candidates,
                model_name=model,
                img_type=img_type,
            )
            print(f"{img_type} {model} succeeded (bs={bs_used})")

        except RuntimeError as e:
            if "all batch sizes failed" in str(e):
                print(f"{img_type} {model} failed: {e}")
                continue
            raise
          
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
