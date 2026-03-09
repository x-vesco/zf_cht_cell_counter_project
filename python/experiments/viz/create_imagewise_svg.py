import os
import sys
import itertools
from pathlib import Path
from datetime import datetime

## our directory 
from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import copy_new_dir

def visualize_bbox_dir(
    *,
    img_dir: str | Path,
    base_inf_dir: str | Path,
    img_type: str,
    aug_type: str,
    rgb_to_grey: str
    ):
    img_dir = Path(img_dir).expanduser().resolve()
    base_inf_dir = Path(base_inf_dir).expanduser().resolve()
    base_inf_dir.mkdir(parents=True, exist_ok=True)

    inf_dir = base_inf_dir / img_type / "full_images"
    inf_dir.mkdir(parents=True, exist_ok=True)
    
    crop_rot_dir = base_inf_dir / img_type / "crop_and_rotated"
    patch_dir = base_inf_dir / img_type / "patches"
    crop_rot_bbox_svg_dir = base_inf_dir / img_type / "cr_prelim"
    cht_bbox_svg_dir = base_inf_dir / img_type / "cht_seg"
    patch_bbox_svg_dir = base_inf_dir / img_type / "patch_og_images"
    patch_label_viz_dir = base_inf_dir / img_type / "patch_gt_panels"
    label_color_viz_dir = base_inf_dir / img_type / "gt_inst_col"
    label_bw_viz_dir = base_inf_dir / img_type / "gt_inst_bw"
    rgb_border_viz_dir = base_inf_dir / img_type / "gt_img"
    
    # copy only needed files
    copy_new_dir(img_dir, inf_dir, needed_exts=("_seg.npy", ".json"))
    
    ph, cht, _ = dir_image_proc_cht(
        root_dir=inf_dir,
        cht_train_dir=crop_rot_dir,
        patch_dir=patch_dir,
        patch_height=None,
        cht_final_dim=None,
        print_img=True,
        rotation_marigin=None,
        aug_type=aug_type,
        rgb_to_grey=rgb_to_grey,
        crop_rot_bbox_svg_dir = crop_rot_bbox_svg_dir,
        cht_bbox_svg_dir=cht_bbox_svg_dir, 
        patch_bbox_svg_dir=patch_bbox_svg_dir, 
        patch_label_viz_dir=patch_label_viz_dir,
        label_color_viz_dir=label_color_viz_dir,
        label_bw_viz_dir=label_bw_viz_dir,
        rgb_border_viz_dir=rgb_border_viz_dir,
    )
    print(f"Created {img_type} ph {ph}, cht {cht} HSPC image directory")  
    

TEST_DIR_DICT = {
    "keyence":  Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/test_mip").expanduser(),
    "chemscreen": Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_2026_samp").expanduser()
    }
    
DIR_DICT = {
    "keyence":  Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images").expanduser(),
    "chemscreen": Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_upd").expanduser()
    }

base_inf_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/prelim_paper_viz/proccess_viz").expanduser()

for img_type, path in DIR_DICT.items():
    visualize_bbox_dir(
      img_dir=path,
      base_inf_dir=base_inf_dir,
      img_type=img_type,
      aug_type="original",
      rgb_to_grey="stdgreyconv"
      )
