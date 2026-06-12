from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
from zf_cht_cell_counter.utils.image_io import _load_seg_mask
from pathlib import Path
import numpy as np

path = str(Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/11132024/40x_stitched_edited_images").expanduser().resolve())

def calc_med_cell_p95_for_seg_dir(seg_dir, recursive=False):
    seg_dir = Path(seg_dir).expanduser()

    pattern = "**/*_seg.npy" if recursive else "*_seg.npy"
    seg_paths = sorted(seg_dir.glob(pattern))

    if not seg_paths:
        raise FileNotFoundError(f"No *_seg.npy files found in: {seg_dir}")
  
    mask_list = []
    for seg_path in seg_paths:
        mask = _load_seg_mask(seg_path)
        mask_list.append(mask)
    return calc_med_cell_p95(mask_list)
  
print(calc_med_cell_p95_for_seg_dir(path))
