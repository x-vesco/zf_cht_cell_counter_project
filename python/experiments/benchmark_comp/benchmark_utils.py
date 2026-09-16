import numpy as np
import tifffile as tiff
from pathlib import Path
from typing import Optional, Union, Tuple, List, Iterator
import torch
import torch.nn.functional as F
from torchvision.io import decode_image, ImageReadMode
import os 
import sys
from datetime import datetime
import socket
import json 
from math import sqrt, pi
from shutil import copy2
import re
from skimage.segmentation import relabel_sequential
import imageio.v3 as iio


## to get median cell area calculation
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
from zf_cht_cell_counter.utils.image_io import rgb_to_one_channel
from zf_cht_cell_counter.utils.viz import map_tp_fp_fn
from zf_cht_cell_counter.utils.file_io import is_blocked_model_input_name

## loading for the other generalist inference runs
from zf_cht_cell_counter.utils.measure_compute import (
  start_inference_record, 
  joint_measure_compute
)
from zf_cht_cell_counter.postproc.assemble import assemble_probs_per_dir

_PATCH_STEM_RE = re.compile(r"^(?P<root>.+)_p(?P<idx>\d+)$")
LoadedSample = Tuple[
    torch.Tensor,
    np.ndarray,
    Optional[np.ndarray],
    Optional[str],
    Optional[str],
    Optional[Tuple[int, int]],
]

def _patch_sort_key(seg_path: Path, seg_suffix: str) -> Tuple[str, int, int, str]:
    """
    Ensure patches from the same image root (e.g. foo_p01, foo_p02) are adjacent.
    Non-patch files keep deterministic ordering under their own stem.
    """
    stem = seg_path.name[:-len(seg_suffix)] if seg_path.name.endswith(seg_suffix) else seg_path.stem
    m = _PATCH_STEM_RE.match(stem)
    if m is None:
        return stem, 1, -1, stem
    return m.group("root"), 0, int(m.group("idx")), stem


def _ensure_writable(a: np.ndarray) -> np.ndarray:
    """Make sure numpy arrays passed into torch.from_numpy are writable + contiguous."""
    a = np.asarray(a)
    # torch.from_numpy requires writable; contiguous is also safer/faster
    if (not a.flags.writeable) or (not a.flags["C_CONTIGUOUS"]):
        a = np.array(a, copy=True, order="C")
    return a

def _is_blocked_stem(stem: str) -> bool:
    """
    Treat flow-derived stems (e.g. *_flows) as blocked regardless of raw extension.
    """
    return any(
        is_blocked_model_input_name(f"{stem}{ext}")
        for ext in (".tif", ".tiff", ".png")
    )

## expects CHW returns binary uint8
def read_mask_png_binary(path: Union[str, Path]) -> np.ndarray:
    t = decode_image(str(path), mode=ImageReadMode.UNCHANGED)
    if t.ndim == 3:
        t = t[0]  # HW
    # binarize to uint8 
    y = (t > 0).to(torch.uint8).cpu().numpy()
    return y
  
def _ensure_writable_label(lab: np.ndarray) -> np.ndarray:
    return _ensure_writable(lab)

def _to_8bit(raw: np.ndarray) -> np.ndarray:
    from torch_em.transform.raw import normalize
    """
    Accept raw as (H,W), (H,W,C), or (C,H,W).
    Return (3,H,W) uint8, always.
    Drops alpha channel if present.
    """
    x = np.asarray(raw)

    # --- make CHW ---
    if x.ndim == 2:
        x = x[None, ...]  # (1,H,W)
    elif x.ndim == 3:
        # HWC -> CHW if last axis looks like channels
        if x.shape[-1] in (1, 3, 4) and x.shape[0] not in (1, 3, 4):
            x = np.transpose(x, (2, 0, 1))  # (C,H,W)
        # else assume already CHW
    else:
        raise ValueError(f"Unexpected raw shape {x.shape}")

    # --- enforce 3 channels ---
    c = x.shape[0]
    if c == 1:
        x = np.repeat(x, 3, axis=0)
    elif c == 3:
        pass
    elif c >= 4:
        x = x[:3]  # drop alpha/extra channels
    else:
        raise ValueError(f"Unexpected channel count {c} for raw shape {x.shape}")

    # --- normalize -> uint8 ---
    x = normalize(x).astype(np.float16, copy=False)
    x = (x * 255.0).astype(np.uint8, copy=False)

    # torch.from_numpy safety
    if (not x.flags.writeable) or (not x.flags["C_CONTIGUOUS"]):
        x = np.array(x, copy=True, order="C")
    return x

def _identity(raw: np.ndarray) -> np.ndarray:
    from torch_em.data.datasets.light_microscopy.neurips_cell_seg import to_rgb
    raw = to_rgb(raw)
    return _ensure_writable(raw)

def _cellpose_raw_trafo(x: np.ndarray) -> np.ndarray:
    from torch_em.data.datasets.light_microscopy.neurips_cell_seg import to_rgb
    r, g, b = x
    assert g.max() != 0

    if r.max() == 0:
        assert b.max() == 0
        x = np.concatenate([g[None]] * 3, axis=0)
    elif r.max() != 0 and g.max() != 0:
        x = np.stack([g, r, np.zeros_like(b)], axis=0)

    x = to_rgb(x)
    return _ensure_writable(x)


def img_rgb_to_tensor(path: Union[str, Path], device=None, normalize01: bool = False) -> torch.Tensor:
    """Loads TIFF or PNG/JPG/etc. into (CHW) float16 tensor."""
    path = Path(path)
    suf = path.suffix.lower()

    if suf in (".tif", ".tiff"):
        x = tiff.imread(str(path))
    else:
        x = iio.imread(str(path))  # supports png/jpg/etc.

    x = np.asarray(x)

    # grayscale (H,W) -> (H,W,1)
    if x.ndim == 2:
        x = x[..., None]

    # RGBA -> RGB
    if x.ndim == 3 and x.shape[2] == 4:
        x = x[..., :3]

    if x.ndim != 3:
        raise ValueError(f"Expected image with shape (H,W,C) for {path}, got {x.shape}")

    x = np.ascontiguousarray(x)
    t = torch.from_numpy(x).permute(2, 0, 1).contiguous()  # (C,H,W)

    # Convert to float16 
    t = t.to(torch.float16)

    # Optional normalize
    if normalize01:
        # If uint8-like range, divide by 255
        # (If your data aren't 8-bit, you might want a different rule.)
        t = t.div_(255.0)

    if device is not None:
        t = t.to(device, non_blocking=True)

    return t

def relabel_seg(list_nps, dtype=np.uint16):
    seq_list = []
    for l in list_nps:
        relab, _, _ = relabel_sequential(l) 
        seq_list.append(relab.astype(dtype, copy=False))
    return seq_list
  
def _load_seg_npy(seg_path: Union[str, Path]) -> np.ndarray:
    seg_path = Path(seg_path)
    y = np.load(seg_path, allow_pickle=True)
    if isinstance(y, np.ndarray) and y.dtype == object:
        y = y.item()
        if isinstance(y, dict) and "masks" in y:
            y = y["masks"]
    y = np.asarray(y)
    if y.ndim != 2:
        raise ValueError(f"Expected 2D mask for {seg_path}, got shape {y.shape}")
    max_val = np.max(y)
    if max_val < 255:
        return y.astype(np.uint8, copy=False)
    return y.astype(np.int16, copy=False)

def load_run_bundle(run_json: Path) -> dict:
    with open(run_json, "r") as f:
        return json.load(f)

def resize_instance_mask_to_hw(mask_hw: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    """Nearest-neighbor resize for instance-labeled masks."""
    m = torch.from_numpy(mask_hw.astype(np.int32)).unsqueeze(0).unsqueeze(0).float()
    m = F.interpolate(m, size=hw, mode="nearest")
    out = m.squeeze(0).squeeze(0).to(torch.int32).cpu().numpy()
    out, _, _ = relabel_sequential(out)
    return out

def save_tensor_lists(
    search_dir: Union[str, Path],
    raw_exts: Tuple[str, ...] = (".tif", ".tiff", ".TIF", ".TIFF", ".png", ".PNG"),
    seg_suffix: str = "_seg.npy",
    exclude_png_suffixes: Tuple[str, ...] = ("_mask.png", "_croprot.png", "_full.png"),
    device=None,
    normalize01: bool = True,
    remove_empty: bool = False,
    return_cht_seg: bool = False,
    return_img_paths: bool = False,
    return_cached_label_paths: bool = False,
    return_real_label_paths: bool = False,
    return_og_hw: bool = False,
    lazy: bool = False,
):
    search_dir = Path(search_dir).expanduser().resolve()

    cache_dir = search_dir / "_cache_micro_sam_labels"
    if return_cached_label_paths:
        cache_dir.mkdir(parents=True, exist_ok=True)

    seg_paths = sorted(search_dir.glob(f"*{seg_suffix}"), key=lambda p: _patch_sort_key(p, seg_suffix))

    def _iter_samples():
        for seg_p in seg_paths:
            stem = seg_p.name[:-len(seg_suffix)]
            if _is_blocked_stem(stem):
                continue
              
            raw_p: Optional[Path] = None
            for ext in raw_exts:
                cand = search_dir / f"{stem}{ext}"
                if not cand.exists():
                    continue

                if is_blocked_model_input_name(cand.name):
                    continue
                  
                if cand.suffix.lower() == ".png":
                    lname = cand.name.lower()
                    if any(lname.endswith(sfx.lower()) for sfx in exclude_png_suffixes):
                        continue
                raw_p = cand
                break

            if raw_p is None:
                continue

            label_hw_np = _load_seg_npy(seg_p)

            if remove_empty and np.count_nonzero(label_hw_np) == 0:
                continue

            cht: Optional[np.ndarray] = None
            if return_cht_seg:
                cht_path = search_dir / f"{stem}_mask.png"
                if not cht_path.exists():
                    continue
                cht = read_mask_png_binary(cht_path)
                if cht.shape != label_hw_np.shape:
                    raise ValueError(
                        f"CHT shape mismatch for {stem}: cht {cht.shape} vs label {label_hw_np.shape}"
                    )

            chw_t = img_rgb_to_tensor(raw_p, device=device, normalize01=normalize01)

            if label_hw_np.shape != (chw_t.shape[1], chw_t.shape[2]):
                raise ValueError(
                    f"Shape mismatch for {stem}: raw {tuple(chw_t.shape)} vs mask {label_hw_np.shape}"
                )

            cached_label_path: Optional[str] = None
            if return_cached_label_paths:
                out_lab = cache_dir / f"{stem}_seg.tif"
                mx = int(label_hw_np.max()) if label_hw_np.size else 0
                if mx <= 255:
                    lab_to_write = label_hw_np.astype(np.uint8, copy=False)
                else:
                    lab_to_write = label_hw_np.astype(np.uint16, copy=False)
                iio.imwrite(str(out_lab), lab_to_write)
                cached_label_path = str(out_lab)

            img_path = str(raw_p) if return_img_paths else None
            real_label_path = str(seg_p) if return_real_label_paths else None
            og_hw = (int(chw_t.shape[1]), int(chw_t.shape[2])) if return_og_hw else None

            yield chw_t, label_hw_np, cht, img_path, cached_label_path, real_label_path, og_hw

    if lazy:
        return _iter_samples()

    chw_t_raws: List[torch.Tensor] = []
    label_nps: List[np.ndarray] = []
    cht_nps: List[np.ndarray] = []
    img_paths: List[str] = []
    label_img_paths: List[str] = []
    real_label_paths: List[str] = []
    og_hws: List[Tuple[int, int]] = []

    for chw_t, label_hw_np, cht, img_path, cached_label_path, real_label_path, og_hw in _iter_samples():
        chw_t_raws.append(chw_t)
        label_nps.append(label_hw_np)
        if return_cht_seg and cht is not None:
            cht_nps.append(cht)
        if return_img_paths and img_path is not None:
            img_paths.append(img_path)
        if return_cached_label_paths and cached_label_path is not None:
            label_img_paths.append(cached_label_path)
        if return_real_label_paths and real_label_path is not None:
            real_label_paths.append(real_label_path)
        if return_og_hw and og_hw is not None:
            og_hws.append(og_hw)

    if len(label_nps) == 0:
        raise RuntimeError(f"No pairs loaded from {search_dir}. Found {len(seg_paths)} seg files")

    print(f"Loaded Dataset: {len(label_nps)} pairs. Example raw={tuple(chw_t_raws[0].shape)} mask={label_nps[0].shape}")

    if return_og_hw:
        if return_cht_seg and return_img_paths and return_cached_label_paths and return_real_label_paths:
            return chw_t_raws, label_nps, cht_nps, img_paths, label_img_paths, real_label_paths, og_hws
        if return_img_paths and return_cached_label_paths and return_real_label_paths:
            return chw_t_raws, label_nps, img_paths, label_img_paths, real_label_paths, og_hws
        if return_img_paths and return_real_label_paths:
            return chw_t_raws, label_nps, img_paths, real_label_paths, og_hws
        if return_real_label_paths:
            return chw_t_raws, label_nps, real_label_paths, og_hws
        if return_cht_seg and return_img_paths and return_cached_label_paths:
            return chw_t_raws, label_nps, cht_nps, img_paths, label_img_paths, og_hws
        if return_img_paths and return_cached_label_paths:
            return chw_t_raws, label_nps, img_paths, label_img_paths, og_hws
        if return_cht_seg and return_img_paths:
            return chw_t_raws, label_nps, cht_nps, img_paths, og_hws
        if return_cht_seg:
            return chw_t_raws, label_nps, cht_nps, og_hws
        if return_img_paths:
            return chw_t_raws, label_nps, img_paths, og_hws
        return chw_t_raws, label_nps, og_hws

    if return_cht_seg and return_img_paths and return_cached_label_paths and return_real_label_paths:
        return chw_t_raws, label_nps, cht_nps, img_paths, label_img_paths, real_label_paths
    if return_img_paths and return_cached_label_paths and return_real_label_paths:
        return chw_t_raws, label_nps, img_paths, label_img_paths, real_label_paths
    if return_img_paths and return_real_label_paths:
        return chw_t_raws, label_nps, img_paths, real_label_paths
    if return_real_label_paths:
        return chw_t_raws, label_nps, real_label_paths
    if return_cht_seg and return_img_paths and return_cached_label_paths:
        return chw_t_raws, label_nps, cht_nps, img_paths, label_img_paths
    if return_img_paths and return_cached_label_paths:
        return chw_t_raws, label_nps, img_paths, label_img_paths
    if return_cht_seg and return_img_paths:
        return chw_t_raws, label_nps, cht_nps, img_paths
    if return_cht_seg:
        return chw_t_raws, label_nps, cht_nps
    if return_img_paths:
        return chw_t_raws, label_nps, img_paths
    return chw_t_raws, label_nps
  

    if return_cht_seg and return_img_paths and return_cached_label_paths:
        return chw_t_raws, label_nps, cht_nps, img_paths, label_img_paths
    if return_img_paths and return_cached_label_paths:
        return chw_t_raws, label_nps, img_paths, label_img_paths
    if return_cht_seg and return_img_paths:
        return chw_t_raws, label_nps, cht_nps, img_paths
    if return_cht_seg:
        return chw_t_raws, label_nps, cht_nps
    if return_img_paths:
        return chw_t_raws, label_nps, img_paths
    return chw_t_raws, label_nps
## -------------creating raw and label transforms-------------------------------
def target_hw_from_params(
    hw: Tuple[int, int],
    *,
    final_hw: Optional[int] = None,
    scale_factor: Optional[float] = None,
) -> Optional[Tuple[int, int]]:
    # 1) final_hw overrides everything (square)
    if final_hw is not None:
        fh = int(final_hw)
        if fh <= 0:
            raise ValueError(f"final_hw must be > 0, got {final_hw}")
        return (fh, fh)

    # 2) otherwise use per-sample scale_factor
    if scale_factor is None:
        return None
    sf = float(scale_factor)
    if abs(sf - 1.0) < 1e-6:
        return None

    h, w = hw
    return (max(1, int(round(h * sf))), max(1, int(round(w * sf))))

class RawResizeTransform:
    def __init__(
        self,
        *,
        rgb_to_grey: str = "pick_red",
        final_hw: Optional[int] = None,
        scale_factor: Optional[float] = None,
        model_family: str = "micro_sam",
        crop_to_cht_bbox_flag: bool = False,
        cht_bbox_halo: int = 5,        
    ):
        self.rgb_to_grey = rgb_to_grey
        self.final_hw = final_hw
        self.scale_factor = scale_factor
        self.model_family = model_family
        self.crop_to_cht_bbox_flag = crop_to_cht_bbox_flag
        self.cht_bbox_halo = max(0, int(cht_bbox_halo))

    def _crop_bbox_slices(self, cht_hw: np.ndarray) -> Optional[Tuple[slice, slice]]:
        cht_hw = np.asarray(cht_hw)
        if cht_hw.ndim != 2:
            raise ValueError(f"Expected 2D CHT array, got {cht_hw.shape}")
        yy, xx = np.nonzero(cht_hw > 0)
        if yy.size == 0:
            return None
        h, w = cht_hw.shape
        y0 = max(0, int(yy.min()) - self.cht_bbox_halo)
        y1 = min(h, int(yy.max()) + 1 + self.cht_bbox_halo)
        x0 = max(0, int(xx.min()) - self.cht_bbox_halo)
        x1 = min(w, int(xx.max()) + 1 + self.cht_bbox_halo)
        return slice(y0, y1), slice(x0, x1)
      
    def __call__(self, x: Union[torch.Tensor, np.ndarray], cht_binary: Optional[np.ndarray] = None) -> np.ndarray:
        if x.ndim != 3:
            raise ValueError(f"Expected CHW, got {tuple(x.shape)}")

        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)

        x = x.to(torch.float32)
        if self.crop_to_cht_bbox_flag:
            if cht_binary is not None:
                bbox = self._crop_bbox_slices(cht_binary)
                if bbox is not None:
                    y_sl, x_sl = bbox
                    x = x[:, y_sl, x_sl]        

        if self.rgb_to_grey not in ("none", "rgb"):
            x = rgb_to_one_channel(x, self.rgb_to_grey)  

        target_hw = target_hw_from_params(
            (int(x.shape[1]), int(x.shape[2])),
            final_hw=self.final_hw,
            scale_factor=self.scale_factor,
        )
        if target_hw is not None:
            x = F.interpolate(
                x.unsqueeze(0), size=target_hw, mode="bilinear", align_corners=False
            ).squeeze(0)
        family = self.model_family.lower()
        maxv = float(x.max().item()) if x.numel() > 0 else 0.0
        minv = float(x.min().item()) if x.numel() > 0 else 0.0

        # micro-sam + cellpose paths use 8-bit
        if family in {"micro_sam", "microsam", "cellpose_sam", "cellpose"}:
            if maxv <= 1.0 and minv >= 0.0:
                x = x * 255.0
            elif maxv > 255.0 or minv < 0.0:
                den = max(maxv - minv, 1e-6)
                x = (x - minv) / den
                x = x * 255.0
            x = torch.clamp(x, 0.0, 255.0).to(torch.uint8)
            return x.cpu().numpy()

        # stardist is float-based.
        if family in {"stardist", "float"}:
            if maxv > 1.0 or minv < 0.0:
                if maxv <= 255.0 and minv >= 0.0:
                    x = x / 255.0
                else:
                    den = max(maxv - minv, 1e-6)
                    x = (x - minv) / den
            x = torch.clamp(x, 0.0, 1.0).to(torch.float32)
            return x.cpu().numpy()

        raise ValueError(
            f"Unknown model_family='{self.model_family}'. "
            "Expected one of: micro_sam, cellpose_sam, cellpose, stardist."
        )

        return x.cpu().numpy() 
      
## same resize function
class LabelResizeTransform:
    def __init__(
        self,
        *,
        final_hw: Optional[int] = None,
        scale_factor: Optional[float] = None,
        crop_to_cht_bbox_flag: bool = False,
        cht_bbox_halo: int = 5,        
    ):
        self.final_hw = final_hw
        self.scale_factor = scale_factor

        self.crop_to_cht_bbox_flag = crop_to_cht_bbox_flag
        self.cht_bbox_halo = max(0, int(cht_bbox_halo))

    def _crop_bbox_slices(self, cht_hw: np.ndarray) -> Optional[Tuple[slice, slice]]:
        cht_hw = np.asarray(cht_hw)
        if cht_hw.ndim != 2:
            raise ValueError(f"Expected 2D CHT array, got {cht_hw.shape}")
        yy, xx = np.nonzero(cht_hw > 0)
        if yy.size == 0:
            return None
        h, w = cht_hw.shape
        y0 = max(0, int(yy.min()) - self.cht_bbox_halo)
        y1 = min(h, int(yy.max()) + 1 + self.cht_bbox_halo)
        x0 = max(0, int(xx.min()) - self.cht_bbox_halo)
        x1 = min(w, int(xx.max()) + 1 + self.cht_bbox_halo)
        return slice(y0, y1), slice(x0, x1)

    def __call__(self, y_hw: np.ndarray, cht_binary: Optional[np.ndarray] = None) -> np.ndarray:
        
        y = np.asarray(y_hw)
        if y.ndim != 2:
            raise ValueError(f"Expected HW label, got {y.shape}")

        y = y.astype(np.int32, copy=False)
        if self.crop_to_cht_bbox_flag:
            if cht_binary is not None:
                bbox = self._crop_bbox_slices(cht_binary)
                if bbox is not None:
                    y_sl, x_sl = bbox
                    y = y[y_sl, x_sl]
                    
        target_hw = target_hw_from_params(
            (int(y.shape[0]), int(y.shape[1])),
            final_hw=self.final_hw,
            scale_factor=self.scale_factor,
        )

        if target_hw is None:
            out, _, _ = relabel_sequential(y)
        else:
            yt = torch.from_numpy(np.ascontiguousarray(y)).unsqueeze(0).unsqueeze(0).to(torch.float32)
            yt = F.interpolate(yt, size=target_hw, mode="nearest")
            out = yt.squeeze(0).squeeze(0).to(torch.uint8).cpu().numpy()
            out, _, _ = relabel_sequential(out)

        return out.astype(np.uint8, copy=False)

def build_dir_lists(
    test_dir: Union[str, Path],
    rgb_to_grey: str,
    final_hw: Optional[int],
    scale_factor: Optional[float],
    remove_empty: bool = True,    
    model_family: str = "micro_sam",    
    axis: str = "CHW",
    squeeze_img: bool = False,
    lazy: bool = False,
    return_cht_seg: bool = True,
    return_img_paths: bool = True,
    return_og_hw: bool = True,
    crop_to_cht_bbox_flag: bool = False,
    cht_bbox_halo: int = 5,    
):
    test_dir = Path(test_dir).expanduser().resolve()
    assert test_dir.exists(), f"Directory: {test_dir} does not exist"

    raw_transform = RawResizeTransform(
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        model_family=model_family,
        crop_to_cht_bbox_flag=crop_to_cht_bbox_flag,
        cht_bbox_halo=cht_bbox_halo,
    )
    label_transform = LabelResizeTransform(
        final_hw=final_hw,
        scale_factor=scale_factor,
        crop_to_cht_bbox_flag=crop_to_cht_bbox_flag,
        cht_bbox_halo=cht_bbox_halo,        
    )

    def _parse_lazy_sample(sample: Tuple) -> Tuple[torch.Tensor, np.ndarray, Optional[np.ndarray], Optional[str], Optional[Tuple[int, int]]]:
        """
        Parse a sample from save_tensor_lists(..., lazy=True).
        """
        if len(sample) >= 7:
            img, seg, cht, img_path, _cached_label_path, _real_label_path, og_hw = sample
            return img, seg, cht, img_path, og_hw
          
        if len(sample) == 6:
            img, seg, cht, img_path, _cached_label_path, og_hw = sample
            return img, seg, cht, img_path, og_hw
    
        if len(sample) < 2:
            raise ValueError(f"Malformed lazy sample: expected at least 2 fields, got {len(sample)}")
    
        img = sample[0]
        seg = sample[1]
    
        idx = 2
        cht = sample[idx] if return_cht_seg and idx < len(sample) else None
        idx += 1 if return_cht_seg else 0
    
        img_path = sample[idx] if return_img_paths and idx < len(sample) else None
        idx += 1 if return_img_paths else 0
    
        og_hw = sample[idx] if return_og_hw and idx < len(sample) else None
        return img, seg, cht, img_path, og_hw

    def _iter_prepped() -> Iterator:
        lazy_samples = save_tensor_lists(
            search_dir=test_dir,
            normalize01=False,
            remove_empty=remove_empty,
            return_cht_seg=(return_cht_seg or crop_to_cht_bbox_flag),
            return_img_paths=return_img_paths,
            return_og_hw=return_og_hw,
            lazy=True,
        )

        for sample in lazy_samples:

            img, seg, cht, img_path, og_hw = _parse_lazy_sample(sample)

            if return_og_hw and og_hw is None:
                # fallback for older/compact tuple formats where og_hw may be omitted
                og_hw = (int(seg.shape[0]), int(seg.shape[1]))

            if crop_to_cht_bbox_flag and cht is None:
                raise ValueError(
                    "crop_to_cht_bbox_flag=True requires CHT masks, but none were loaded."
                )
            img = raw_transform(img, cht_binary=cht)
                
            if axis == "HWC":
                img = np.transpose(img, (1, 2, 0))
    
            if squeeze_img and img.ndim == 3:
                if axis == "CHW" and img.shape[0] == 1:
                    img = img[0]
                elif axis == "HWC" and img.shape[-1] == 1:
                    img = img[..., 0]
    
            seg = label_transform(seg, cht_binary=cht)
            if return_cht_seg and cht is not None:
                cht = label_transform(cht, cht_binary=cht)
            if return_og_hw and crop_to_cht_bbox_flag:
                og_hw = (int(seg.shape[0]), int(seg.shape[1]))
                
            out = [img, seg]
            if return_cht_seg:
                out.append(cht)
            if return_img_paths:
                out.append(img_path)
            if return_og_hw:
                out.append(og_hw)
    
            yield tuple(out)
            
    if lazy:
        return _iter_prepped()

    img_np_raws: List[np.ndarray] = []
    label_nps: List[np.ndarray] = []
    cht_nps: List[np.ndarray] = []
    img_paths: List[str] = []
    og_hws: List[Tuple[int, int]] = []

    for sample in _iter_prepped():
        img_np_raws.append(sample[0])
        label_nps.append(sample[1])

        idx = 2
        if return_cht_seg:
            cht_nps.append(sample[idx])
            idx += 1
        if return_img_paths:
            img_paths.append(sample[idx])
            idx += 1
        if return_og_hw:
            og_hws.append(sample[idx])

    out = [img_np_raws, label_nps]
    if return_cht_seg:
        out.append(cht_nps)
    if return_img_paths:
        out.append(img_paths)
    if return_og_hw:
        out.append(og_hws)

    return tuple(out)
  
def list_images(
    input_dir: Path,
    *,
    exts: Tuple[str, ...] = (".png", ".PNG", ".jpg", ".jpeg", ".tif", ".tiff", ".TIF", ".TIFF"),
    exclude_png_suffixes: Tuple[str, ...] = ("_mask.png", "_croprot.png", "_full.png"),
) -> List[Path]:
    input_dir = Path(input_dir).expanduser().resolve()
    paths = []

    for p in sorted(input_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix not in exts:
            continue

        lname = p.name.lower()
        if any(lname.endswith(sfx.lower()) for sfx in exclude_png_suffixes):
            continue
        if is_blocked_model_input_name(p.name):
            continue
          
        paths.append(p)

    return paths

def list_files_by_name_suffix(
    input_dir: Union[str, Path],
    *,
    include_suffixes: Tuple[str, ...],
    exclude_suffixes: Tuple[str, ...] = (),
    recursive: bool = False,
) -> List[Path]:
    input_dir = Path(input_dir).expanduser().resolve()

    it = input_dir.rglob("*") if recursive else input_dir.iterdir()
    paths: List[Path] = []

    for p in sorted(it):
        if not p.is_file():
            continue

        lname = p.name.lower()
        if not any(lname.endswith(s.lower()) for s in include_suffixes):
            continue
        if any(lname.endswith(s.lower()) for s in exclude_suffixes):
            continue

        paths.append(p)

    return paths

def find_diameter_aware_scale_factor(
    input_dir: Union[str, Path],
    goal_diameter: float,
    *,
    seg_suffixes: Tuple[str, ...] = ("_seg.npy",),
    exclude_suffixes: Tuple[str, ...] = ("_inst.npy", "_probs.npy"),
    recursive: bool = False,
) -> float:
    seg_paths = list_files_by_name_suffix(
        input_dir,
        include_suffixes=seg_suffixes,
        exclude_suffixes=exclude_suffixes,
        recursive=recursive,
    )

    if not seg_paths:
        raise FileNotFoundError(
            f"No segmentation files found in {Path(input_dir).resolve()} "
            f"matching suffixes {seg_suffixes} (recursive={recursive})."
        )

    seg_npys = [_load_seg_npy(p) for p in seg_paths]

    med_area, p95_area = calc_med_cell_p95(
        mask=seg_npys,
        med_cell_area=None,
        ninety_five_perc_area=None,
    )

    est_diam_px = 2.0 * sqrt(float(med_area) / pi)
    scale_factor = float(goal_diameter) / max(est_diam_px, 1e-6)

    print("Since neither final_hw nor scale_factor were defined, estimated cell diameter from masks.")
    print(
        f"Estimated median diameter: {est_diam_px:.2f} px; "
        f"target: {goal_diameter:.1f} px (mean from Cellpose-SAM training)"
    )
    print(f"Computed scale_factor: {scale_factor:.4f}")
    return scale_factor, med_area, p95_area
  
def create_inference_lists(
        inf_dir: Union[str, Path], 
        rgb_to_grey: str,
        final_hw: Optional[int], 
        scale_factor: Optional[float],
        model_family: str = "micro_sam",        
        axis: str = "CHW",
        squeeze_img: bool = False,
        exclude_png_suffixes: tuple = ("_mask.png", "_croprot.png", "_full.png"),
    ):
    """
    Load images for inference and apply the same resizing / preprocessing
    logic used during training.
    args:
        inf_dir (str or Path):
            Directory containing inference images.

        rgb_to_grey (str):
            Strategy for converting RGB → grayscale inside RawResizeTransform
            (e.g., "pick_red", "mean", etc.).

        final_hw (int, optional):
            If provided, images are resized to (final_hw, final_hw).
            Overrides scale_factor.

        scale_factor (float, optional):
            If provided (and final_hw is None), scales image spatial
            dimensions by this factor.

        axis (str, default="CHW"):
            Output image format.
            - "CHW" → (C, H, W)
            - "HWC" → (H, W, C)

        squeeze_img (bool, default=False):
            If True and image has a single channel, remove the
            singleton channel dimension.

        exclude_png_suffixes (tuple):
            PNG filename suffixes to exclude when collecting images.
    returns:
        img_np_raws (List[np.ndarray]):
            List of processed image arrays.

        img_paths (List[str]):
            Corresponding list of image file paths.

        hw_list (List[Tuple[int, int]]):
            Original (H, W) dimensions before resizing.
    """
    inf_dir = Path(inf_dir).expanduser().resolve()
    assert inf_dir.exists(), f"Directory: {test_dir} does not exist"
    
    img_np_raws: List[np.ndarray] = []
    img_paths: List[str] = []  
    hw_list: List[tuple] = []
    ## same normalization and resizing as training + test loaders
    raw_transform = RawResizeTransform(
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,    
        scale_factor=scale_factor,
        model_family=model_family,        
    )

    all_img_paths = list_images(inf_dir, exclude_png_suffixes=exclude_png_suffixes)
    if len(all_img_paths) == 0:
        raise RuntimeError(f"No images found in {inf_dir}")

    for p in all_img_paths:
        chw_t = img_rgb_to_tensor(p, device=None, normalize01=False)
        H0, W0 = int(chw_t.shape[1]), int(chw_t.shape[2])
        img = raw_transform(chw_t)  # CHW numpy
        if axis == "HWC":
            img = np.transpose(img, (1,2,0))
        if squeeze_img and img.ndim == 3:
            if axis == "CHW" and img.shape[0] == 1:
                img = img[0]            # (1,H,W) -> (H,W)
            elif axis == "HWC" and img.shape[-1] == 1:
                img = img[..., 0]       # (H,W,1) -> (H,W)
        img_np_raws.append(img)
        img_paths.append(p)
        hw = (H0, W0)
        hw_list.append(hw)
    return img_np_raws, img_paths, hw_list

def make_manifest(split_name, raw_paths, label_paths, example_raw_shape=None, example_label_shape=None):
    return {
        "split": split_name,
        "n": len(raw_paths),
        "raw_paths": list(map(str, raw_paths)),
        "label_paths": list(map(str, label_paths)),
        "example_raw_shape": list(example_raw_shape) if example_raw_shape is not None else None,
        "example_label_shape": list(example_label_shape) if example_label_shape is not None else None,
    }

def save_run_bundle(
    *,
    out_dir: Union[str,Path],            
    args,
    derived: dict,              
    manifests: dict,
    name: str = "run_config",
):
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "timestamp_local": datetime.now().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "script": str(Path(__file__).name),
        "cwd": str(Path.cwd()),

        "args": vars(args),        # CLI defaults + overrides
        "derived": derived,        # computed variables you care about

        "manifests": manifests,    # file lists, counts, example shapes
    }

    p = out_dir / f"{name}.json"
    with open(p, "w") as f:
        json.dump(bundle, f, indent=2, default=str)
    print(f"[INFO] wrote: {p}")
    return p

def save_val_preds(
    preds: List[np.ndarray],
    img_paths: List[str],
    og_hws: List[tuple],
    save_dir: Optional[Path],
    save_overlap: bool = False,
):
  
    if save_dir is None:
        return

    from shutil import copy2

    save_dir = Path(save_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    resolved_img_paths = [Path(img_path).expanduser().resolve() for img_path in img_paths]
    for img_path in resolved_img_paths:
        if not img_path.exists():
            continue

        # Always seed the validation directory with the source image and
        # available sidecars. Generalist models may fail to emit an instance
        # prediction for some patches, but stitching still needs those patch
        # inputs to preserve the original geometry/order.
        copy2(img_path, save_dir / img_path.name)
        for sidecar in (
            img_path.with_name(f"{img_path.stem}_seg.npy"),
            img_path.with_name(f"{img_path.stem}_mask.png"),
            img_path.with_name(f"{img_path.stem}_mask.npy")
            
        ):
            if sidecar.exists():
                copy2(sidecar, save_dir / sidecar.name)

    for pred, img_path, og_hw in zip(preds, resolved_img_paths, og_hws):
        if pred is None or not img_path.exists():
            continue
          
        seg_p = img_path.with_name(f"{img_path.stem}_seg.npy")
        out_inst = save_dir / f"{img_path.stem}_inst.npy"
        pred_og = resize_instance_mask_to_hw(mask_hw=pred, hw=og_hw)
        np.save(out_inst, pred_og)

        if save_overlap == True and seg_p.exists():
            bg_img = str(img_path)
            root_name = img_path.stem
            use_gt_mask = _load_seg_npy(seg_p)
            # Use the same resized prediction that is written to disk so
            # overlap visualizations compare masks in the GT/image frame.
            for roi_style in ("bbox", "outline"):
                map_tp_fp_fn(
                    gt_masks=use_gt_mask,
                    pred_masks=pred_og,
                    iou_threshold=float(0.5),
                    roi_style=roi_style,
                    background=bg_img,
                    save_path=str(save_dir / f"{root_name}_overlap_{roi_style}.png"),
                )
                
def annot_agree_recreate(
    patch_dir: Optional[Union[Path, str]],
    geom_config: Optional[Union[Path, str]] = None,
    partition: str = "validation",
    run_config_json: Optional[Union[Path, str]] = None,    
):
    import json
    
    if geom_config is None or patch_dir is None:
        return None
  
    patch_dir = Path(patch_dir).expanduser().resolve()
    if not patch_dir.exists():
        patch_dir = patch_dir / partition
    if not patch_dir.exists():
        patch_dir = patch_dir / partition / "patches"
        
    target_dir = patch_dir.parent / "stitched"
    target_dir.mkdir(parents=True, exist_ok=True)

    geom_config = Path(geom_config).expanduser().resolve()

    with open(geom_config, "r") as gcfg:
        g = json.load(gcfg)

    crop_and_rotated_dir = Path(g["crop_and_rotated_dir"]).expanduser().resolve() / partition
    print(crop_and_rotated_dir)
    cht_final_dim = tuple(g["cht_final_dim"]) if isinstance(g["cht_final_dim"], list) else g["cht_final_dim"]
    cutoff = g.get("stitch_cutoff", None)
    aug_type = "original"
    rgb_to_grey = "rgb"
    ext_interest = "_inst.npy"
    cp_thresh = [0.5]
    mca = 9.0
    p95 = 18.0
    
    cfg_json_path: Optional[Path] = None
    if run_config_json is not None:
        cfg_json_path = Path(run_config_json).expanduser().resolve()
        if not cfg_json_path.exists():
            print(f"[WARN] run_config_json does not exist: {cfg_json_path}; using defaults")
            cfg_json_path = None

    if cfg_json_path is not None:
        try:
            with open(cfg_json_path, "r", encoding="utf-8") as rcf:
                run_cfg = json.load(rcf)
            mca = float(run_cfg.get("med_cell_area", mca))
            p95 = float(run_cfg.get("ninety_five_perc_area", p95))
            aug_type = str(run_cfg.get("aug_type", aug_type))
            rgb_to_grey = str(run_cfg.get("rgb_to_grey", rgb_to_grey))
            ext_interest="_probs.npy"
            print(
                f"[INFO] Loaded annot-agreement params from {cfg_json_path.name}: "
                f"med_cell_area={mca}, ninety_five_perc_area={p95}, "
                f"aug_type={aug_type}, rgb_to_grey={rgb_to_grey}"
            )
        except Exception as e:
            print(f"[WARN] Failed to parse {cfg_json_path}: {e}; using defaults")
          
    save_name = f"{partition}_metrics.csv"

    out_csv = assemble_probs_per_dir(
        image_dir=str(crop_and_rotated_dir),
        patch_dir=str(patch_dir),
        cht_final_dim=cht_final_dim,
        target_dir=str(target_dir),
        validation=True,
        cellprob_thresholds=cp_thresh,
        med_cell_area=mca,
        ninety_five_perc_area=p95,
        ext_interest=ext_interest,
        cutoff=cutoff,
    )

    return out_csv
