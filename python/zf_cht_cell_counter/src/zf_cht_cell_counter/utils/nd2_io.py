from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union
import numpy as np
from PIL import Image

ChannelMode = Literal["R", "G", "B", "GREY", "RGB"]
OutputDType = Literal["float32", "uint8", "uint16"]

def _require_nd2():
    """Lazy import for nd2. Called if ND2 actually used."""
    try:
        import nd2 as nd2_tp
    except ImportError as e:
        raise ImportError(
            "ND2 functionality requires the 'nd2' package.\n"
            "Install it via your optional extras, e.g.:\n"
            "    pip install zf_cht_cell_counter[nd2]\n"
            "or\n"
            "    pip install nd2"
        ) from e
    return nd2_tp
  
def normalize01(img: np.ndarray) -> np.ndarray:
    """Normalize image to [0, 1] float range. Constant arrays become zeros."""
    img = img.astype(np.float32, copy=False)
    vmin = float(img.min())
    vmax = float(img.max())
    if vmax <= vmin:
        return np.zeros_like(img, dtype=np.float32)
    return (img - vmin) / (vmax - vmin)
  
def channel_mip(arr: np.ndarray, channel_idx: int) -> np.ndarray:
    if arr.ndim != 4:
        raise ValueError(f"Expected (Z, C, Y, X), got shape {arr.shape}")
    if not (0 <= channel_idx < arr.shape[1]):
        raise ValueError(f"channel_idx={channel_idx} is out of bounds for C={arr.shape[1]}")
    return np.max(arr[:, channel_idx, :, :], axis=0)

def read_nd2_stack(nd2_path: Union[str, Path]) -> np.ndarray:
    nd2_tp = _require_nd2()
    arr = nd2_tp.imread(str(nd2_path))
    if arr.ndim != 4:
        raise ValueError(f"Expected nd2 stack shape (Z, C, Y, X), got {arr.shape}")
    return arr

def nd2_chan_to_idx(nd2_chan: str, nd2_rgb_index: str) -> int:
    nd2_rgb_index = str(nd2_rgb_index).upper()
    nd2_chan = str(nd2_chan).upper()
    if nd2_chan == "GREY":
        return 0
    if nd2_chan not in nd2_rgb_index:
        raise ValueError(f"Channel {nd2_chan} not present in nd2_rgb_index={nd2_rgb_index}")
    return nd2_rgb_index.index(nd2_chan)
  
def resolve_nd2_rgb_to_grey(
    nd2_chan: Optional[Literal["R", "G", "B", "GREY"]],
    current_rgb_to_grey: str,
) -> str:
    if nd2_chan is None:
        return current_rgb_to_grey
    mapping = {"R": "pick_red", "G": "pick_green", "B": "pick_blue", "GREY": "stdgreyconv"}
    try:
        return mapping[nd2_chan]
    except KeyError:
        raise ValueError(f"nd2_chan must be one of {list(mapping)}, got {nd2_chan!r}")

def load_nd2_mip(
    nd2_path: Union[str, Path],
    channel: ChannelMode,
    nd2_rgb_index: str = "GR",
    dtype: OutputDType = "float32",
    bit_depth: int = 12,
) -> np.ndarray:
    """Unified ND2 loader for channel-select MIP.

    channel: one of R/G/B/GREY/RGB
    dtype: one of float32/uint8/uint16
    """
    arr = read_nd2_stack(nd2_path)
    _, c, y, x = arr.shape
    nd2_rgb_index = nd2_rgb_index.upper()
    if len(nd2_rgb_index) != c:
        raise ValueError(f"nd2_rgb_index length {len(nd2_rgb_index)} must equal #channels C={c}")

    maxv = (1 << bit_depth) - 1
    channel = channel.upper()

    if channel in ("R", "G", "B", "GREY"):
        ch_idx = nd2_chan_to_idx(channel, nd2_rgb_index)
        mip = channel_mip(arr, ch_idx).astype(np.float32)
        if dtype == "float32":
            return normalize01(mip)
        if dtype == "uint8":
            mip01 = normalize01(mip)
            return np.clip(mip01 * 255.0, 0, 255).astype(np.uint8)
        if dtype == "uint16":
            return np.clip(mip, 0, maxv).astype(np.uint16)
        raise ValueError(f"Unsupported dtype={dtype}")

    if channel == "RGB":
        color_to_idx = {"R": 0, "G": 1, "B": 2}
        for ch in nd2_rgb_index:
            if ch not in color_to_idx:
                raise ValueError(f"nd2_rgb_index can only contain R/G/B for RGB mode, got {nd2_rgb_index!r}")

        rgb = np.zeros((y, x, 3), dtype=np.float32)
        for nd2_chan_i, letter in enumerate(nd2_rgb_index):
            rgb_chan = color_to_idx[letter]
            rgb[..., rgb_chan] = normalize01(channel_mip(arr, nd2_chan_i))

        if dtype == "float32":
            return rgb
        if dtype == "uint8":
            return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        if dtype == "uint16":
            return np.clip(rgb * 65535.0, 0, 65535).astype(np.uint16)
        raise ValueError(f"Unsupported dtype={dtype}")
    else:
      raise ValueError("channel must be one of 'R', 'G', 'B', 'GREY', or 'RGB'")

def one_channel_mip_nd2(file: Union[str, Path], nd2_rgb_index: str = "GR", bit_depth: int = 12, out_mode: Literal["float01", "uint16"] = "uint16") -> np.ndarray:
    dtype = "float32" if out_mode == "float01" else "uint16"
    return load_nd2_mip(file, channel="RGB", nd2_rgb_index=nd2_rgb_index, dtype=dtype, bit_depth=bit_depth)      

def export_nd2_channel_mips(nd2_dir, out_dir=None, nd2_rgb_index: str = "GR", bit_depth: int = 12, verbose: bool = True, save_rgb_u8: bool = True):
    nd2_dir = Path(nd2_dir)
    out_dir = nd2_dir if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nd2_files = sorted(f for f in nd2_dir.iterdir() if f.suffix.lower() == ".nd2")
    if verbose:
        print(f"Found {len(nd2_files)} ND2 files in {nd2_dir}")

    widths = []
    for f in nd2_files:
        rgb16 = load_nd2_mip(f, channel="RGB", nd2_rgb_index=nd2_rgb_index, dtype="uint16", bit_depth=bit_depth)
        _, w, _ = rgb16.shape
        widths.append(w)      
        if save_rgb_u8:      
            rgb_u8 = (rgb16 / 257).astype(np.uint8)
            Image.fromarray(rgb_u8, mode="RGB").save(out_dir / f"{f.stem}.png")
        Image.fromarray(rgb16, mode="I;16").save(out_dir / f"{f.stem}_full.png")

    new_cht_final_dim = int(np.percentile(widths, 95)) if widths else 0
    print(f"Changing CHT final dimension to {new_cht_final_dim} reflecting directory")
    return new_cht_final_dim    
  
def _first_hw_from_nd2(file):
    arr = read_nd2_stack(file)
    return arr.shape[-2], arr.shape[-1]
