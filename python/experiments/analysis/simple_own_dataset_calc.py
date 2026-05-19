import os
from typing import List, Optional
import numpy as np
import pandas as pd
from skimage.measure import regionprops

from zf_cht_cell_counter.utils.nd2_io import _require_nd2
from zf_cht_cell_counter.utils.image_io import _load_seg_mask

def _collect_image_paths(dir: str, nd2_chan: Optional[str]=None) -> List[str]:
    dir = os.path.expanduser(dir)
    dir = os.path.expandvars(dir)
    dir = os.path.abspath(dir)

    if not os.path.exists(dir):
        raise FileNotFoundError(f"Directory does not exist: {dir}")
    if not os.path.isdir(dir):
        raise NotADirectoryError(f"Not a directory: {dir}")

    files = os.listdir(dir)

    if isinstance(nd2_chan, str):
        nd2_paths = sorted(
            os.path.join(dir, f)
            for f in files
            if f.lower().endswith(".nd2")
        )
        if nd2_paths:
            return nd2_paths
          
    tif_paths = sorted(
        os.path.join(dir, f)
        for f in files
        if f.lower().endswith((".tif", ".tiff"))
        and not f.lower().endswith("_mask.tif") ## probably not needed
    )
    return tif_paths

def _get_image_hw(img_pth: str):
    ext = os.path.splitext(img_pth)[1].lower()

    def _hw_from_shape(shape):
        if len(shape) == 2:
            return int(shape[0]), int(shape[1])

        if len(shape) == 3 and shape[-1] in (1, 3, 4):
            return int(shape[0]), int(shape[1])

        if len(shape) == 3 and shape[0] in (1, 3, 4):
            return int(shape[1]), int(shape[2])

        return int(shape[-2]), int(shape[-1])

    if ext in (".tif", ".tiff"):
        import tifffile as tiff
        arr = tiff.imread(img_pth)
        return _hw_from_shape(arr.shape)

    if ext == ".nd2":
        nd2 = _require_nd2()

        try:
            with nd2.ND2File(img_pth) as f:
                H = f.sizes.get("Y")
                W = f.sizes.get("X")
                if H is not None and W is not None:
                    return int(H), int(W)
        except Exception:
            pass
        ## more expensive
        arr = nd2.imread(img_pth)
        return _hw_from_shape(arr.shape)

    raise ValueError(f"Unsupported image extension: {ext} ({img_pth})")
import os
import numpy as np
import pandas as pd
from skimage.measure import regionprops

def summarize_images(img_paths, img_type: str):
    per_image_rows = []
    per_cell_rows = []
    missing_json = []
    missing_seg = []
    
    for img_pth in img_paths:
        base_pth, _ = os.path.splitext(img_pth)
        seg_pth = f"{base_pth}_seg.npy"
        json_pth = f"{base_pth}.json"

        H, W = _get_image_hw(img_pth)

        seg_exists = os.path.exists(seg_pth)
        json_exists = os.path.exists(json_pth)
        
        if not os.path.exists(json_pth):
            missing_json.append(base_pth)
        if not os.path.exists(seg_pth):
            missing_seg.append(base_pth)

        labels_size = np.nan
        n_cells = np.nan
        area_mean = np.nan
        area_median = np.nan
        area_min = np.nan
        area_max = np.nan

        if seg_exists:
            seg_np = _load_seg_mask(seg_pth)

            if not np.issubdtype(seg_np.dtype, np.integer):
                seg_np = seg_np.astype(np.int32)

            labels = np.unique(seg_np)
            labels_fg = labels[labels != 0]
            n_cells = int(labels_fg.size)
            labels_size = int(labels.size)

            areas = np.asarray([r.area for r in regionprops(seg_np)], dtype=float)

            if areas.size:
                area_mean = float(areas.mean())
                area_median = float(np.median(areas))
                area_min = float(areas.min())
                area_max = float(areas.max())

            for i, a in enumerate(areas, start=1):
                per_cell_rows.append({
                    "image_path": img_pth,
                    "seg_path": seg_pth,
                    "cell_index": i,
                    "area": float(a),
                    "img_type": str(img_type),
                })

        per_image_rows.append({
            "image_path": img_pth,
            "seg_path": seg_pth,        
            "json_path": json_pth,      
            "seg_exists": bool(seg_exists),
            "json_exists": bool(json_exists),
            "seg_and_json": bool(seg_exists and json_exists),
            "height": int(H),
            "width": int(W),
            "n_unique_labels_including_bg": labels_size,
            "n_cells": n_cells,
            "area_mean": area_mean,
            "area_median": area_median,
            "area_min": area_min,
            "area_max": area_max,
            "img_type": str(img_type),
        })
        
    print(f"Missing JSON ({len(missing_json)})")
    for b in sorted(missing_json):
        print(f"  {b}")

    print(f"Missing _seg.npy ({len(missing_seg)})")
    for b in sorted(missing_seg):
        print(f"  {b}")
        
    df_images = pd.DataFrame(per_image_rows)
    df_cells = pd.DataFrame(per_cell_rows)

    return df_images, df_cells

def run_simple_dirwise(dir, img_type, nd2_chan):
    img_paths = _collect_image_paths(dir=dir, nd2_chan=nd2_chan)
    df_imgs, df_cells = summarize_images(img_paths, img_type=img_type)
    return df_imgs, df_cells
  
KEYENCE_DIR = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images'
CHEMSCREEN_DIR = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_upd'
UW_DIR = '~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/labelled/uw_images'

OUTPUT_DIR = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/prelim_paper_viz/own_dataset_summary")
os.makedirs(OUTPUT_DIR, exist_ok=True)

key_i_df, key_c_df = run_simple_dirwise(dir=KEYENCE_DIR, img_type = "keyence", nd2_chan=None)
cs_i_df, cs_c_df = run_simple_dirwise(dir=CHEMSCREEN_DIR, img_type = "chem_screen", nd2_chan=None)
uw_i_df, uw_c_df = run_simple_dirwise(dir=UW_DIR, img_type = "uw", nd2_chan="G")

i_comb_df = pd.concat([key_i_df, cs_i_df, uw_i_df], axis=0)
c_comb_df = pd.concat([key_c_df, cs_c_df, uw_c_df], axis=0)

i_comb_df.to_csv(os.path.join(OUTPUT_DIR, 'imagewise_own_datasets_basic.csv'), index=False)
c_comb_df.to_csv(os.path.join(OUTPUT_DIR, 'cellwise_own_datasets_basic.csv'), index=False)
