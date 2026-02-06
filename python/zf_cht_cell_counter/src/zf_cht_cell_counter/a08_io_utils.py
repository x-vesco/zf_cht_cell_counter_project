import torch
import numpy as np
from typing import Optional, Literal
from torchvision.io import decode_image, ImageReadMode
import torchvision.transforms.functional as TF

def normalize9999(
    X,
    lower=0.01,
    upper=99.99,
    bg_eps=1,          # in DN; for 0–1 images interpreted as bg_eps/255
    channel_axis=-1,   # -1 for HWC, 0 for CHW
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

    # Move channels back if we moved them
    if need_move:
        out = np.moveaxis(out, -1, channel_axis)

    if is_torch:
        return torch.from_numpy(out).to(device=device, dtype=torch.float32)
    else:
        return out.astype(np.float32, copy=False)

## to get rgb conversion before augmentations      
def rgb_to_one_channel(x: torch.Tensor, rgb_to_grey: str) -> torch.Tensor:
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

def path_to_np_rgbconv(
    path: str,
    rgb_to_grey: str = "stdgreyconv",
    aug_type: str = "original",
) -> np.ndarray:

    img_tensor = decode_image(str(path), mode=ImageReadMode.RGB) # CHW, uint8
    img_tensor = TF.convert_image_dtype(img_tensor, torch.float32) # CHW, float32 in [0,1]

    if rgb_to_grey not in ("none", "rgb"):
        img_tensor = rgb_to_one_channel(img_tensor, rgb_to_grey) # likely 1HW

    if "normalize" in aug_type:
        img_tensor = normalize9999(img_tensor, channel_axis=0) # CHW in/out

    img_np = img_tensor.detach().cpu().numpy()
    if img_np.ndim == 3 and img_np.shape[0] == 1:
        img_np = img_np.squeeze(0) # drop channel only

    return img_np

def _require_nd2():
    """Lazy import for nd2. Called if ND2 actually used."""
    try:
        import nd2
    except ImportError as e:
        raise ImportError(
            "ND2 functionality requires the 'nd2' package.\n"
            "Install it via your optional extras, e.g.:\n"
            "    pip install zf_cht_cell_counter[nd2]\n"
            "or\n"
            "    pip install nd2"
        ) from e
    return nd2

def resolve_nd2_rgb_to_grey(
    nd2_chan: Optional[Literal["R", "G", "B", "GREY"]],
    current_rgb_to_grey: str,
) -> str:
    """
    Map an ND2 channel-mode to your aug_type/rgb_to_grey flag.
    If nd2_chan is None, returns  rgb_to_grey unchanged.
    """
    if nd2_chan is None:
        return current_rgb_to_grey
      
    mapping = {
        "R": "pick_red",
        "G": "pick_green",
        "B": "pick_blue",
        "GREY": "stdgreyconv",
    }
    try:
        return mapping[nd2_chan]
    except KeyError:
        raise ValueError(f"nd2_chan must be one of {list(mapping)}, got {nd2_chan!r}")
      

