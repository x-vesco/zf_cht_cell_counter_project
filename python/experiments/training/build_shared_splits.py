from pathlib import Path
from shutil import copy2
import os
import json

from zf_cht_cell_counter.preproc.splitting import png_train_test_part
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import copy_new_dir

PARTITIONS = ("train", "test", "validation")

def merge_split_dirs(source_dirs, dest_dir):
    dest_dir = Path(dest_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    for src_dir in source_dirs:
        src_dir = Path(src_dir).expanduser().resolve()
        if not src_dir.exists():
            continue

        for root, _, files in os.walk(src_dir):
            root = Path(root)
            rel_root = root.relative_to(src_dir)
            out_root = dest_dir / rel_root
            out_root.mkdir(parents=True, exist_ok=True)

            for fname in files:
                copy2(root / fname, out_root / fname)

    return dest_dir


def copy_to_all_img_split(base_dir):
    base_dir = Path(base_dir).expanduser().resolve()
    dest_dir = base_dir / "all_img_split"
    dest_dir.mkdir(parents=True, exist_ok=True)

    merge_split_dirs([base_dir / "full_img_split", base_dir / "large_img_split"], dest_dir)
    return dest_dir


def process_one_source(
    source_name: str,
    gt_dir: Path,
    dest_root: Path,
    cutoff: int = 2048,
    perc_test: float = 0.2,
    perc_val: float = 0.2,
    aug_type: str = "original",
    rgb_to_grey: str = "pick_red",
    hspc_rgb_to_grey_override: str | None = None,
    cht_rgb_to_grey_override: str | None = None,    
    stitch_cutoff: int = 1080,
    nd2_rgb_index: str =  "GR",
    hspc_nd2_chan: str = "G",
    cht_nd2_chan: str = "R",
    write_patch_files: bool = True,
    output_mode: str = "npy",
    write_crop_and_rotated: bool = True,                      
    ):
    dest_dir = (dest_root / source_name).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1) Copy only image + label assets needed for split/training
    copy_new_dir(str(gt_dir), str(dest_dir), needed_exts=("_seg.npy", ".json"))

    # 2) Build full split
    png_train_test_part(
        str(dest_dir),
        str(dest_dir / "full_img_split"),
        perc_test=perc_test,
        perc_val=perc_val,
        max_dim=cutoff,
        nd2_chan=cht_nd2_chan,
    )

    # 3) Build large split (if present)
    large_dir = dest_dir / "full_img_split" / "large_imgs"
    has_large = large_dir.is_dir() and any(large_dir.iterdir())
    if has_large:
        png_train_test_part(
            str(large_dir),
            str(dest_dir / "large_img_split"),
            perc_test=perc_test,
            perc_val=perc_val,
            max_dim=None,
        )

    # 4) all_img_split = full + large
    all_img_dir = copy_to_all_img_split(dest_dir)

    # 5) Build CHT crops/patches with train-derived geometry reused for val/test
    patch_height_local = None
    cht_final_dim_local = None

    for split in PARTITIONS:
        root_dir = all_img_dir / split
        if not root_dir.exists():
            continue

        patch_height_local, cht_final_dim_local, _ = dir_image_proc_cht(
            root_dir=root_dir,
            cht_train_dir=dest_dir / "crop_and_rotated" / split,
            patch_dir=dest_dir / "patches" / split,
            patch_height=patch_height_local,
            cht_final_dim=cht_final_dim_local,
            print_img=False,
            rotation_marigin=None,
            aug_type=aug_type,
            rgb_to_grey=rgb_to_grey,
            nd2_rgb_index=nd2_rgb_index,
            hspc_nd2_chan=hspc_nd2_chan,
            cht_nd2_chan=cht_nd2_chan,
            write_patch_files=write_patch_files,
            output_mode=output_mode,
            write_crop_and_rotated=write_crop_and_rotated,
        )

    # 6) Write geom_config
    split_cutoff = cutoff if source_name == "chem_screen" else None
    config_dict = {
        "crop_and_rotated_dir": str(dest_dir / "crop_and_rotated"),
        "patch_height": patch_height_local,
        "cht_final_dim": cht_final_dim_local,
        "aug_type": aug_type,
        "rgb_to_grey": rgb_to_grey,
        "stitch_cutoff": stitch_cutoff,
        "split_cutoff": split_cutoff,
    }

    json_path = dest_dir / "geom_config.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)

    print(f"[{source_name}] wrote {json_path}")
    return dest_dir


def build_combined(dest_root: Path, names=("chem_screen", "keyence"), aug_type="original", rgb_to_grey="pick_red", stitch_cutoff=641):
    combined_dest = (dest_root / "combined").expanduser().resolve()
    combined_dest.mkdir(parents=True, exist_ok=True)

    # merge full + large
    merge_split_dirs([dest_root / n / "full_img_split" for n in names], combined_dest / "full_img_split")
    merge_split_dirs([dest_root / n / "large_img_split" for n in names], combined_dest / "large_img_split")
    combined_all = copy_to_all_img_split(combined_dest)

    # run patching per constituent all_img_split to preserve geometry behavior
    patch_height_global = None
    cht_dims_by_source = {}

    for n in names:
        source_all = dest_root / n / "all_img_split"
        if not source_all.exists():
            continue

        dim_local = None
        for split in PARTITIONS:
            root_dir = source_all / split
            if not root_dir.exists():
                continue
            patch_height_global, dim_local, _ = dir_image_proc_cht(
                root_dir=root_dir,
                cht_train_dir=combined_dest / "crop_and_rotated" / split,
                patch_dir=combined_dest / "patches" / split,
                patch_height=patch_height_global,
                cht_final_dim=dim_local,
                print_img=False,
                rotation_marigin=None,
                aug_type=aug_type,
                rgb_to_grey=rgb_to_grey,
            )
        cht_dims_by_source[n] = dim_local

    config_dict = {
        "crop_and_rotated_dir": str(combined_dest / "crop_and_rotated"),
        "patch_height": patch_height_global,
        "cht_final_dim": cht_dims_by_source,   # dict per source
        "aug_type": aug_type,
        "rgb_to_grey": rgb_to_grey,
        "stitch_cutoff": stitch_cutoff,
        "split_cutoff": None,
    }

    json_path = combined_dest / "geom_config.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)

    print(f"[combined] wrote {json_path}")
    return combined_dest

if __name__ == "__main__":
    BASE_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images").expanduser()
    DEST_ROOT = BASE_DIR / "shared_splits"

    DIR_DICT = {
        "uw_images_alt": BASE_DIR / "labelled" / "uw_images",
    }

    for source_name, gt_dir in DIR_DICT.items():
        process_one_source(
            source_name=source_name,
            gt_dir=gt_dir,
            dest_root=DEST_ROOT,
            cutoff=2048,
            perc_test=0.2,
            perc_val=0.2,
            aug_type="original",
            rgb_to_grey="pick_red",
            stitch_cutoff=1200,
        )
