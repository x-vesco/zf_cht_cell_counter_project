from pathlib import Path
from typing import Optional
import os 
import sys
import numpy as np
import imageio.v3 as iio

current_dir = os.path.dirname(__file__)
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)
from benchmark_comp.benchmark_utils import save_tensor_lists

def _bbox_slices_from_mask(mask_hw: np.ndarray, halo: int) -> Optional[tuple[slice, slice]]:
    yy, xx = np.nonzero(np.asarray(mask_hw) > 0)
    if yy.size == 0:
        return None
    h, w = mask_hw.shape
    halo = max(0, int(halo))
    y0 = max(0, int(yy.min()) - halo)
    y1 = min(h, int(yy.max()) + 1 + halo)
    x0 = max(0, int(xx.min()) - halo)
    x1 = min(w, int(xx.max()) + 1 + halo)
    return slice(y0, y1), slice(x0, x1)

def _materialize_crop_by_cht_dataset(img_dir: Path, halo: int = 5) -> Path:
    """
    Build cropped dataset tree with partition folders under:
      <img_dir_parent>/crop_by_cht/{train,test,validation}
    when img_dir is named all_img_split; otherwise under <img_dir>/crop_by_cht.
    """
    img_dir = Path(img_dir).expanduser().resolve()
    if img_dir.name == "all_img_split":
        crop_root = img_dir.parent / "crop_by_cht"
    else:
        crop_root = img_dir / "crop_by_cht"

    for partition in ("train", "test", "validation"):
        split_dir = img_dir / partition
        if not split_dir.exists():
            continue
        out_dir = crop_root / partition
        out_dir.mkdir(parents=True, exist_ok=True)

        lazy_samples = save_tensor_lists(
            search_dir=split_dir,
            normalize01=False,
            remove_empty=False,
            return_cht_seg=True,
            return_img_paths=True,
            return_og_hw=False,
            lazy=True,
        )

        for sample in lazy_samples:
            img_t, seg_np, cht_np, img_path = sample[:4]
            stem = Path(str(img_path)).stem
            bbox = _bbox_slices_from_mask(cht_np, halo=halo)

            img_np = img_t.detach().cpu().numpy()
            seg_np = np.asarray(seg_np)
            cht_np = np.asarray(cht_np)
            if bbox is not None:
                y_sl, x_sl = bbox
                img_np = img_np[:, y_sl, x_sl]
                seg_np = seg_np[y_sl, x_sl]
                cht_np = cht_np[y_sl, x_sl]

            raw_hwc = np.transpose(img_np, (1, 2, 0))
            raw_hwc = np.clip(raw_hwc, 0, 255).astype(np.uint8, copy=False)
            seg_save = seg_np.astype(np.int32, copy=False)
            cht_save = (cht_np > 0).astype(np.uint8, copy=False) * 255

            iio.imwrite(str(out_dir / f"{stem}.tif"), raw_hwc)
            np.save(str(out_dir / f"{stem}_seg.npy"), seg_save)
            iio.imwrite(str(out_dir / f"{stem}_mask.png"), cht_save)

    return crop_root

base_share = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits").expanduser().resolve()
domains = ["chem_screen", "keyence", "combined"]

for d in domains:
    src_dir = base_share / d / "all_img_split"
    _materialize_crop_by_cht_dataset(img_dir=src_dir, halo=5)
