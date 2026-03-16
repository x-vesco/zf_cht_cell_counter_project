"""
Creating directories for generalist model training
"""
from pathlib import Path
from shutil import copy2
import os

from zf_cht_cell_counter.preproc.splitting import png_train_test_part
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import copy_new_dir


def copy_to_all_img_split(base_dir):
    base_dir = Path(base_dir).expanduser().resolve()
    src_dirs = [
        base_dir / "full_img_split",
        base_dir / "large_img_split",
    ]
    dest_dir = base_dir / "all_img_split"
    dest_dir.mkdir(parents=True, exist_ok=True)

    for src_dir in src_dirs:
        if not src_dir.exists():
            continue

        for root, _, files in os.walk(src_dir):
            root = Path(root)
            rel_root = root.relative_to(src_dir)
            out_root = dest_dir / rel_root
            out_root.mkdir(parents=True, exist_ok=True)

            for fname in files:
                src_file = root / fname
                dest_file = out_root / fname
                copy2(src_file, dest_file)

    return dest_dir


BASE_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images").expanduser()

DIR_DICT = {
    "chem_screen": BASE_DIR / "combined_dirs" / "chem_screen_upd",
    "keyence": BASE_DIR / "keyence_mip_images",
}

DEST_ROOT = BASE_DIR / "training" / "shared_splits"

# --------------------------- hyperparams -------------------------------------
CUTOFF = 2048
AUG_TYPE = "original"
RGB_TO_GREY = "pick_red" 
PARTITIONS = ["train", "test", "validation"]

PERC_TEST = 0.1
PERC_VAL = 0.1
# -----------------------------------------------------------------------------


for source_name, gt_dir in DIR_DICT.items():
    dest_dir = DEST_ROOT / source_name
    dest_dir.mkdir(parents=True, exist_ok=True)

    copy_new_dir(
        str(gt_dir),
        str(dest_dir),
        needed_exts=("_seg.npy", ".json"),
    )

    png_train_test_part(
        str(dest_dir),
        str(dest_dir / "full_img_split"),
        perc_test=PERC_TEST,
        perc_val=PERC_VAL,
        max_dim=CUTOFF,
    )

    large_dir = dest_dir / "full_img_split" / "large_imgs"
    has_large = large_dir.is_dir() and any(large_dir.glob("*.png"))

    if has_large:
        png_train_test_part(
            str(large_dir),
            str(dest_dir / "large_img_split"),
            perc_test=PERC_TEST,
            perc_val=PERC_VAL,
            max_dim=None,
        )

    all_img_dir = copy_to_all_img_split(dest_dir)

    # compute patch sizing from train first, then reuse for test/validation
    patch_height_local = None
    cht_final_dim_local = None

    for t in PARTITIONS:
        root_dir = all_img_dir / t
        if not root_dir.exists():
            continue

        patch_height_local, cht_final_dim_local, _ = dir_image_proc_cht(
            root_dir=root_dir,
            cht_train_dir=dest_dir / "crop_and_rotated" / t,
            patch_dir=dest_dir / "patches" / t,
            patch_height=patch_height_local,
            cht_final_dim=cht_final_dim_local,
            print_img=False,
            rotation_marigin=None,
            aug_type=AUG_TYPE,
            rgb_to_grey=RGB_TO_GREY,
        )
