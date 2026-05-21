import os
import re
import random
from pathlib import Path
from typing import Optional, Literal
import numpy as np
import torch
import tifffile
from PIL import Image
from torchvision.io import decode_image, ImageReadMode
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from zf_cht_cell_counter.utils.nd2_io import load_nd2_mip
TEST_NEW_HSPC_AUG=True

## current type of masks we are creating
MASK_EXTS = (".png", ".npy")
TAIL_MASK_SUFFIXES = tuple(f"_mask{ext}" for ext in MASK_EXTS)

## decode_image alternative
def decode_tiff(path):
    arr = tifffile.imread(path) # HWC numpy, any bit depth
    max_val = float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).float() / max_val  # float CHW [0,1]
    return t

def infer_channel_axis(arr, is_torch=False):
    if arr.ndim == 2:
        return None

    first = arr.shape[0] in (1, 2, 3, 4)
    last  = arr.shape[-1] in (1, 2, 3, 4)

    if first and not last:
        return 0      # CHW
    if last and not first:
        return -1     # HWC
    if first and last:
        return 0 if is_torch else -1

    raise ValueError(
        f"Could not infer channel axis for shape {arr.shape}; pass channel_axis manually."
    )
  
def normalize9999(
    X,
    lower=0.01,
    upper=99.99,
    bg_eps=1,  # in DN; for 0–1 images interpreted as bg_eps/255
    channel_axis="auto", # -1 for HWC, 0 for CHW
):
    """
    Percentile normalization on foreground to [0,1].
    Supports numpy arrays (H,W) or (H,W,C)/(C,H,W) and torch tensors (same shapes).
    Returns the same type and shape as input, float32 for numeric values.
    """
    # np or torch approach
    is_torch = torch.is_tensor(X)
    device = X.device if is_torch else None
    arr = X.detach().cpu().numpy() if is_torch else np.asarray(X)
    if channel_axis == "auto":
        channel_axis = infer_channel_axis(arr, is_torch=is_torch)

    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D/3D array, got ndim={arr.ndim}")

    # move largest channels to last if needed
    need_move = (arr.ndim == 3 and channel_axis != -1)
    if need_move:
        arr = np.moveaxis(arr, channel_axis, -1) 
    # Determine scale regime
    xmin = float(np.nanmin(arr))
    xmax = float(np.nanmax(arr))
    is_unit = (xmax <= 1.1) and (xmin >= -0.1)
    bg_thr = float(bg_eps) / 255.0 if is_unit else float(bg_eps)

    # Foreground mask over spatial dims
    if arr.ndim == 2:
        fg_mask = arr > bg_thr                      # (H,W)
    else:  # HWC
        if arr.shape[-1] == 1:
            fg_mask = arr[..., 0] > bg_thr          # (H,W)
        else:
            fg_mask = np.any(arr > bg_thr, axis=-1) # (H,W)

    # Fallback if empty foreground
    if not np.any(fg_mask):
        loose = arr > (xmin + 1e-6)
        if not np.any(loose):
            out = np.zeros_like(arr, dtype=np.float32)
        else:
            fg_mask = loose
            out = np.zeros_like(arr, dtype=np.float32)
    else:
        out = np.zeros_like(arr, dtype=np.float32)

    # Compute percentiles on foreground
    if arr.ndim == 2:
        vals = arr[fg_mask]  # (N,)
        if vals.size:
            if not (0.0 <= lower < upper <= 100.0):
                raise ValueError("0 <= lower < upper <= 100 required")
            lo = np.nanpercentile(vals, lower)   # scalars
            hi = np.nanpercentile(vals, upper)
            denom = hi - lo
            denom_safe = denom if denom > 1e-8 else 1.0
            v = (arr[fg_mask] - lo) / denom_safe
            out[fg_mask] = np.clip(v, 0.0, 1.0)

    else:  # HWC multi-channel
        vals = arr[fg_mask]  # (N, C)
        if vals.size:
            if not (0.0 <= lower < upper <= 100.0):
                raise ValueError("0 <= lower < upper <= 100 required")
            lo = np.nanpercentile(vals, lower, axis=0)  # (C,)
            hi = np.nanpercentile(vals, upper, axis=0)  # (C,)
            denom = hi - lo
            # SAFE for scalar or vector:
            denom_safe = np.where(denom <= 1e-8, 1.0, denom)
            v = (arr[fg_mask] - lo) / denom_safe        # (N, C)
            out[fg_mask] = np.clip(v, 0.0, 1.0)

    # move channels back if we moved them
    if need_move:
        out = np.moveaxis(out, -1, channel_axis)

    if is_torch:
        return torch.from_numpy(out).to(device=device, dtype=torch.float32)
    else:
        return out.astype(np.float32, copy=False)

## to get rgb conversion before augmentations      
def rgb_to_one_channel(x: torch.Tensor, rgb_to_grey: str) -> torch.Tensor:
  
    if rgb_to_grey in ("none", "rgb"):
        return x
    if x.ndim != 3:
        raise ValueError(f"Expected CxHxW, got {tuple(x.shape)}")
    if x.shape[0] == 4:
        x = x[:3, ...] ## drop presumed alpha if there
    if x.shape[0] == 1:
        return x  # already 1-channel
    if x.shape[0] != 3:
        max_t = x[0].max().item()  
        print(f"Not 3 channels (C={x.shape[0]}). Returning 1st chan: max={max_t:.4f}")
        return x[:1]

    if rgb_to_grey == "stdgreyconv":
        r, g, b = x[0], x[1], x[2]
        y = 0.2989*r + 0.5870*g + 0.1140*b
        return y.unsqueeze(0)
    if rgb_to_grey == "pick_red":
        return x[0:1]
    if rgb_to_grey == "pick_green":
        return x[1:2]
    if rgb_to_grey == "pick_blue":
        return x[2:3]
    if rgb_to_grey == "rep_red":
        return x[0:1].expand(3, -1, -1)
    if rgb_to_grey == "rep_green":
        return x[1:2].expand(3, -1, -1)
    if rgb_to_grey == "rep_blue":
        return x[2:3].expand(3, -1, -1)
    if rgb_to_grey == "auto": ## from CHAT-GPT
        v = x.flatten(1).var(dim=1)
        k = int(torch.argmax(v))
        return x[k:k+1]
      
    raise ValueError(f"Unknown rgb_to_grey for 1ch conversion: {rgb_to_grey}")

  ## in-loop way of converting to correct channel -> dtype -> normalization (if applicable)

def apply_photometric_jitter(
    image_patch: torch.Tensor,
    mask_patch: "torch.Tensor | np.ndarray",
    *,
    is_hspcs: bool,
) -> torch.Tensor:
    """
    Apply brightness/contrast/gamma/saturation jittering.
    Args:
        image_patch: float tensor 
        mask_patch:  torch.Tensor or np.ndarray (used only for mask.max() check in hspcs mode)
        is_hspcs:    True if using the "hspcs" augmentation regime

    Returns:
        Augmented image_patch (same shape/type).
    """
    if torch.is_tensor(mask_patch):
        mask_max = float(mask_patch.max().item())
    else:
        # treats as numpy arrays
        mask_max = float(np.asarray(mask_patch).max())

    if is_hspcs:
        if TEST_NEW_HSPC_AUG:
            if mask_max == 0.0:
                if random.random() < 0.3:
                    image_patch = TF.adjust_brightness(image_patch, random.uniform(0.97, 1.03))
            else:
                if random.random() < 0.8:
                    image_patch = TF.adjust_brightness(image_patch, random.uniform(0.85, 1.15))
                if random.random() < 0.8:
                    image_patch = TF.adjust_contrast(image_patch, random.uniform(0.85, 1.15))
                if random.random() < 0.3:
                    image_patch = TF.adjust_gamma(image_patch, gamma=random.uniform(0.90, 1.10))
                if image_patch.shape[0] == 3 and random.random() < 0.3:
                    image_patch = TF.adjust_saturation(image_patch, random.uniform(0.95, 1.08))
        else:
            if mask_max == 0.0:
                if random.random() < 0.3:
                    image_patch = TF.adjust_brightness(image_patch, random.uniform(0.97, 1.03))
            else:
                if random.random() < 0.5:
                    image_patch = TF.adjust_brightness(image_patch, random.uniform(0.92, 1.08))
                if random.random() < 0.5:
                    image_patch = TF.adjust_contrast(image_patch, random.uniform(0.92, 1.08))
                if random.random() < 0.3:
                    image_patch = TF.adjust_gamma(image_patch, gamma=random.uniform(0.95, 1.07))
    else:
        if random.random() < 0.8:
            image_patch = TF.adjust_brightness(image_patch, random.uniform(0.8, 1.2))
        if random.random() < 0.8:
            image_patch = TF.adjust_contrast(image_patch, random.uniform(0.8, 1.2))
        if image_patch.shape[0] == 3 and random.random() < 0.3:
            image_patch = TF.adjust_saturation(image_patch, random.uniform(0.95, 1.05))

    return image_patch


def proccess_global_norm_patches(
    img_np: np.ndarray,
    mask_np: np.ndarray,
    root_name: str,
    aug_type: str,
    rgb_to_grey: str,
    patch_dir: str,
):
    parent_dir = os.path.basename(os.path.abspath(patch_dir))
    train_aug = (parent_dir == "train")

    # numpy -> torch CHW float in [0,1]
    image_patch = T.ToTensor()(img_np)

    # optional channel conversion
    if rgb_to_grey not in ("none", "rgb"):
        image_patch = rgb_to_one_channel(image_patch, rgb_to_grey)

    # train-only photometric jitter
    if train_aug:
        image_patch = apply_photometric_jitter(
            image_patch,
            mask_np,
            is_hspcs=("hspcs" in aug_type),
        )
    
    # global normalization
    image_patch = normalize9999(image_patch, channel_axis=0)

    return image_patch

    
def _resolve_image_path(json_filename: str, image_path_in_json: str) -> str | None:
    """
    Resolve the actual image path to use for dimension benchmarking.
    - strips directories from imagePath
    - removes '_full' from basename
    - tries png/tif/tiff/nd2 in the json's directory
    """
    target_dir = os.path.dirname(json_filename)
    # LabelMe often stores just a filename, but sometimes includes a subpath
    base_name = os.path.basename(image_path_in_json)
    stem = Path(base_name).stem
    stem = re.sub(r"_full$", "", stem)  
    stem = stem.replace("_full", "")  
    # If the JSON says an extension, try it too (but with cleaned stem)
    # Try common raster first, then ND2.
    candidates = [
        os.path.join(target_dir, stem + ".png"),
        os.path.join(target_dir, stem + ".tif"),
        os.path.join(target_dir, stem + ".tiff"),
        os.path.join(target_dir, stem + ".jpg"),
        os.path.join(target_dir, stem + ".jpeg"),
        os.path.join(target_dir, stem + ".nd2"),
    ]
    candidates.insert(0, os.path.join(target_dir, base_name))
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

def _load_seg_mask(mask_path: str) -> np.ndarray:
  
    obj = np.load(mask_path, allow_pickle=True)
    if isinstance(obj, np.ndarray) and obj.shape == ():
        obj = obj.item()
    if isinstance(obj, dict):
        if "masks" in obj:
            obj = obj["masks"]
        else:
            raise KeyError(f"Expected key 'masks' in {mask_path}, got keys={list(obj.keys())}")
    arr = np.asarray(obj)
    return arr.astype(np.int32, copy=False)

def _norm_path_for_image(path: str) -> Path:
    p = Path(path)
    return p.with_suffix("")  # drops .png/.nd2/etc

def _candidate_norm_path(path: str) -> Path:
    p = Path(path)
    return p.with_suffix("") .with_name(p.stem + "_norm.npy")
    # simpler/safer: use stem directly

def _np_to_chw_float01(arr: np.ndarray) -> torch.Tensor:
    """
    Accepts HW, HWC, or CHW. Returns torch float32 CHW.
    """
    arr = np.asarray(arr)
    if arr.ndim == 2:
        t = torch.from_numpy(arr)[None, ...]  # 1xHxW
        return t
    if arr.ndim == 3:
        # if looks like CHW
        if arr.shape[0] in (1, 3) and arr.shape[1] > 4 and arr.shape[2] > 4:
            return torch.from_numpy(arr)  # CxHxW
        # else assume HWC
        return torch.from_numpy(arr).permute(2, 0, 1)  # CxHxW

    raise ValueError(f"Unsupported norm array shape: {arr.shape}")


def _is_torch_dtype(dtype) -> bool:
    return isinstance(dtype, torch.dtype)

def _is_float_dtype(dtype) -> bool:
    if isinstance(dtype, torch.dtype):
        return dtype in {torch.float16, torch.float32, torch.float64, torch.bfloat16}
    return np.issubdtype(np.dtype(dtype), np.floating)

def _is_uint8_dtype(dtype) -> bool:
    if isinstance(dtype, torch.dtype):
        return dtype == torch.uint8
    return np.dtype(dtype) == np.dtype(np.uint8)

def _as_chw_tensor(arr: np.ndarray) -> torch.Tensor:
    """
    Convert numpy img to CHW torch tensor without changing scale.
    """
    arr = np.asarray(arr)

    if arr.ndim == 2:
        return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)
    if arr.ndim == 3:
        if arr.shape[-1] in (1, 3, 4):  # HWC
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
        if arr.shape[0] in (1, 3, 4):  # CHW
            if arr.shape[0] == 4:
                arr = arr[:3, ...]
            return torch.from_numpy(np.ascontiguousarray(arr))
    raise ValueError(f"Unsupported image shape: {arr.shape}")

def _scale_tensor_to_dtype(t: torch.Tensor, dtype):
    """
    Float outputs are scaled to [0, 1].
    """
    wants_float = _is_float_dtype(dtype)
    wants_uint8 = _is_uint8_dtype(dtype)
    if not wants_float and not wants_uint8:
        raise TypeError(
            f"Unsupported dtype={dtype!r}. Use torch.float32, torch.uint8, np.float32, or np.uint8."
        )
    if t.dtype == torch.uint8:
        t_float01 = t.float() / 255.0
    else:
        t_float = t.float()
        max_val = float(t_float.max().item()) if t_float.numel() else 0.0

        if max_val <= 1.0:
            t_float01 = t_float
        elif max_val <= 255.0:
            t_float01 = t_float / 255.0
        else:
            t_float01 = t_float / 65535.0
    t_float01 = t_float01.clamp(0.0, 1.0)
    if wants_float:
        return t_float01.to(dtype if isinstance(dtype, torch.dtype) else torch.float32)
    return (t_float01 * 255.0).round().clamp(0, 255).to(torch.uint8)

def _return_as_requested_type(t: torch.Tensor, dtype):
    """
    torch dtype -> torch.Tensor in CHW
    numpy dtype -> np.ndarray in HWC

    Single-channel:
      torch -> (1, H, W)
      numpy -> (H, W, 1)
    """
    tens = _scale_tensor_to_dtype(t, dtype)

    if _is_torch_dtype(dtype):
        return tens.to(dtype)

    arr = tens.detach().cpu().numpy().astype(dtype, copy=False)

    # CHW -> HWC for numpy
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
        arr = np.moveaxis(arr, 0, -1)

    return arr

def load_image_dynamic(
    path: str,
    *,
    nd2_rgb_index: Optional[str],
    dtype=torch.float32,
    prefer_norm_npy: bool = True,
    nd2_channel: str = "RGB",
    rgb_to_grey: str = "stdgreyconv",
    squeeze: bool = False,
):
    """
    Loads image as CHW unless squeeze=True.
    If squeeze=True, singleton dimensions are removed, e.g. 1xHxW -> HxW.
    """

    def finish(t: torch.Tensor, suffix: str):
        out = _return_as_requested_type(t, dtype)
    
        if squeeze:
            out = np.squeeze(out) if isinstance(out, np.ndarray) else out.squeeze()
        return out, suffix
    
    path = str(path)
    path_lower = path.lower()

    if prefer_norm_npy:
        norm_path = _candidate_norm_path(path)
        if norm_path.exists():
            arr = np.load(norm_path, allow_pickle=True)
            t = _as_chw_tensor(arr)
            return finish(t, ".png")

    if nd2_rgb_index is not None and path_lower.endswith(".nd2"):
        nd2_dtype = "float32" if _is_float_dtype(dtype) else "uint8"
        arr = load_nd2_mip(
            nd2_path=path,
            channel=nd2_channel,
            nd2_rgb_index=nd2_rgb_index,
            dtype=nd2_dtype,
        )
        t = _as_chw_tensor(arr)
        return finish(t, ".nd2")

    if path_lower.endswith(".npy"):
        arr = np.load(path, allow_pickle=False)
        t = _as_chw_tensor(arr)
        t = rgb_to_one_channel(t, rgb_to_grey=rgb_to_grey)
        return finish(t, ".npy")

    if path_lower.endswith((".tif", ".tiff")):
        with Image.open(path) as im:
            arr = np.array(im)
        t = _as_chw_tensor(arr)
        t = rgb_to_one_channel(t, rgb_to_grey=rgb_to_grey)
        return finish(t, Path(path).suffix.lower())

    t = decode_image(path, mode=ImageReadMode.RGB)
    t = rgb_to_one_channel(t, rgb_to_grey=rgb_to_grey)
    return finish(t, Path(path).suffix.lower())

def to_uint8_for_pil(x: np.ndarray) -> np.ndarray:
    """
    Returns a numpy array suitable for PIL.Image.fromarray:
      - grayscale: (H, W) uint8
      - RGB:       (H, W, 3) uint8
    Accepts:
      - (H,W), (H,W,1), (H,W,3)
      - float in 0..1 OR values already in 0..255
    """

    # squeeze 1 dim
    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]

    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got {x.shape}")

    if x.ndim == 3 and x.shape[-1] == 1:
        x = x[..., 0]

    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got {x.shape}")

    # If RGBA, drop alpha
    if x.ndim == 3 and x.shape[-1] == 4:
        x = x[..., :3]

    # convert to uint8 -- based on highest dimension
    if x.dtype != np.uint8:
        x = x.astype(np.float32, copy=False)
        mx = float(x.max()) if x.size else 0.0
        if mx <= 1.5:          # assume 0-1, converting
            x = np.clip(x, 0.0, 1.0) * 255.0
        else:                  # assume 0-255, stay
            x = np.clip(x, 0.0, 255.0)
        x = x.astype(np.uint8)

    if x.ndim == 3:
        if x.shape[-1] != 3:
            raise ValueError(f"Expected last dim 3 for RGB, got {x.shape}")
    return x

def path_to_np_rgbconv(
    path: str,
    *,
    nd2_rgb_index: Optional[str],
    dtype=torch.float32,
    prefer_norm_npy: bool = True,
    nd2_channel: str = "RGB",
    rgb_to_grey: str = "stdgreyconv",
    squeeze: bool = False,
    aug_type: str,
):
    img_t, _ = load_image_dynamic(
        path=path,
        nd2_rgb_index=nd2_rgb_index,
        dtype=dtype,
        prefer_norm_npy=prefer_norm_npy,
        nd2_channel=nd2_channel,
        rgb_to_grey=rgb_to_grey,
        squeeze=squeeze,
    )
    if "normalize" in aug_type:
        img_t = normalize9999(img_t, channel_axis="auto") 

    return img_t

def find_cht_path(img_base, suffixes=TAIL_MASK_SUFFIXES):
    """
    Return the first existing mask path for a given image base.
    Example candidates:
      sample_mask.png
      sample_mask.tif
      sample_mask.tiff
      sample_mask.npy
    """
    img_base = Path(img_base)
    candidates = [Path(f"{img_base}{suffix}") for suffix in suffixes]
    return next((p for p in candidates if p.exists()), None)
  
def load_binary_cht(
    img_base,
    suffixes=TAIL_MASK_SUFFIXES,
    dtype=np.uint8,
    add_channel_dim=False,
):
    """
    Load binary mask from {img_base}_mask.png/.tif/.tiff/.npy.

    If dtype is a torch dtype, returns torch.Tensor.
    If dtype is a numpy dtype/type, returns np.ndarray.

    Uses foreground = values > 0.
    """
    mask_path = find_cht_path(img_base, suffixes=suffixes)
    if mask_path is None:
        return None, None
    suffix = mask_path.suffix.lower()
    if suffix == ".npy":
        mask_np = np.load(mask_path, allow_pickle=False)
    elif suffix in {".png", ".tif", ".tiff"}:
        with Image.open(mask_path) as im:
            mask_np = np.array(im.convert("L"))
    else:
        raise ValueError(f"Unsupported mask extension: {mask_path}")
    if mask_np.ndim == 3:
        if mask_np.shape[0] == 1:
            mask_np = mask_np[0]
        elif mask_np.shape[-1] == 1:
            mask_np = mask_np[..., 0]
        else:
            mask_np = mask_np[..., 0]
    if mask_np.ndim != 2:
        raise ValueError(f"Unsupported mask shape for {mask_path}: {mask_np.shape}")
    mask_bin = mask_np > 0
    if add_channel_dim:
        mask_bin = mask_bin[None, :, :]
    mask_bin = np.ascontiguousarray(mask_bin)
    if isinstance(dtype, torch.dtype):
        return torch.from_numpy(mask_bin).to(dtype), mask_path
    return mask_bin.astype(dtype), mask_path

