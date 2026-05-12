from __future__ import annotations

from pathlib import Path
from typing import Optional, Literal

import numpy as np
from PIL import Image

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
  
def nd2_chan_to_idx(
    nd2_chan: str,
    nd2_rgb_index: str,
) -> int:
    """
    Convert a channel label like 'R', 'G', 'B', or 'GREY' into
    the corresponding channel index in an ND2 array shaped (Z, C, Y, X).
    i.e: nd2_rgb_index = "GR" G -> 0 R -> 1
    """
    nd2_rgb_index = str(nd2_rgb_index).upper()
    nd2_chan = str(nd2_chan).upper()
    if nd2_chan == "GREY":
        return 0
    if nd2_chan not in nd2_rgb_index:
        raise ValueError(
            f"Channel {nd2_chan} not present in nd2_rgb_index={nd2_rgb_index}"
        )

    return nd2_rgb_index.index(nd2_chan)

def max_project_channel(
    nd2_path: Union[str, Path],
    channel_idx: int,
    normalize: bool = True,
    as_uint8: bool = False,
) -> np.ndarray:
    """
    Extract one channel from an ND2 array and max-project over Z.
    Returns:
    """
    nd2 = _require_nd2()
    nd2_arr = nd2.imread(str(nd2_path)) # (Z, C, Y, X)

    if nd2_arr.ndim != 4:
        raise ValueError(f"Expected nd2_arr shape (Z, C, Y, X), got {nd2_arr.shape}")
    if channel_idx < 0 or channel_idx >= nd2_arr.shape[1]:
        raise ValueError(
            f"channel_idx={channel_idx} is out of bounds for C={nd2_arr.shape[1]}"
        )
    img = np.max(nd2_arr[:, channel_idx, :, :], axis=0).astype(np.float32)
    if normalize:
        max_val = np.max(img)
        if max_val > 0:
            img = img / float(max_val)
    if as_uint8:
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return img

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

def one_channel_mip_nd2(
    file: str,
    nd2_rgb_index: str = "GR",
    bit_depth: int = 12,
    out_mode: Literal["float01", "uint16"] = "uint16",
) -> np.ndarray:
    nd2 = _require_nd2()
    arr = nd2.imread(str(file))  # (Z, C, Y, X)

    if arr.ndim != 4:
        raise ValueError(f"Expected (Z, C, Y, X), got shape {arr.shape}")
    Z, C, Y, X = arr.shape
    if len(nd2_rgb_index) != C:
        raise ValueError(f"nd2_rgb_index length {len(nd2_rgb_index)} must equal #channels C={C}")

    nd2_rgb_index = nd2_rgb_index.upper()
    color_to_idx = {"R": 0, "G": 1, "B": 2}
    for ch in nd2_rgb_index:
        if ch not in color_to_idx:
            raise ValueError(f"nd2_rgb_index can only contain R/G/B, got {nd2_rgb_index!r}")

    maxv = (1 << bit_depth) - 1      # 4095 for 12-bit
    shift = 16 - bit_depth           # 4 for 12-bit

    if out_mode == "float01":
        rgb = np.zeros((Y, X, 3), dtype=np.float32)
    else:
        rgb = np.zeros((Y, X, 3), dtype=np.uint16)

    for nd2_chan_i, letter in enumerate(nd2_rgb_index):
        rgb_chan = color_to_idx[letter]
        mip = np.max(arr[:, nd2_chan_i, :, :], axis=0)  # (Y,X)

        if out_mode == "float01":
            # 12-bit -> float in [0,1]
            mip01 = np.clip(mip, 0, maxv).astype(np.float32) / float(maxv)
            rgb[..., rgb_chan] = mip01
        else:
            # keep 12-bit info, but store in 16-bit container for PNG/viewers
            mip12 = np.clip(mip, 0, maxv).astype(np.uint16)
            rgb[..., rgb_chan] = (mip12 << shift)  # 0..4095 -> 0..65520

    return rgb


def export_nd2_channel_mips(
    nd2_dir,
    out_dir=None,
    nd2_rgb_index: str = "GR",      # ND2 channel0->G, channel1->R (your Nikon 2ch)
    bit_depth: int = 12,
    verbose: bool = True,
    save_rgb_u8: bool = True,   # Windows-friendly composite
):
    nd2_dir = Path(nd2_dir)
    out_dir = nd2_dir if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nd2_files = sorted(f for f in nd2_dir.iterdir() if f.suffix.lower() == ".nd2")
    if verbose:
        print(f"Found {len(nd2_files)} ND2 files in {nd2_dir}")

    widths = []
    for f in nd2_files:
        # 16-bit RGB array (Y,X,3), channels scaled to 0..65535 where present
        rgb16 = one_channel_mip_nd2(
            file=str(f),
            nd2_rgb_index=nd2_rgb_index,
            bit_depth=bit_depth,
            out_mode="uint16",
        )

        if rgb16.ndim != 3 or rgb16.shape[2] != 3:
            raise ValueError(f"Expected (Y,X,3), got {rgb16.shape} for {f.name}")

        h, w, _ = rgb16.shape
        widths.append(w)

        # Save  8-bit RGB for Windows viewer
        if save_rgb_u8:
            # convert 16-bit -> 8-bit by dividing by 257 (~65535/255)
            rgb_u8 = (rgb16 / 257).astype(np.uint8)
            Image.fromarray(rgb_u8, mode="RGB").save(out_dir / f"{f.stem}.png")

        #  Save per-channel 16-bit images are actually (12 bit images)
        Image.fromarray(rgb16, mode="I;16").save(out_dir / f"{f.stem}_full.png")

    new_cht_final_dim = int(np.percentile(widths, 95)) if widths else 0
    print(f"Changing CHT final dimension to {new_cht_final_dim} reflecting directory")
    return new_cht_final_dim
  
def _first_hw_from_nd2(file):
    nd2 = _require_nd2()
    arr = nd2.imread(str(file))

    if arr.ndim != 4:
        raise ValueError(f"Expected (Z, C, Y, X), got shape {arr.shape}")

    H, W = arr.shape[-2], arr.shape[-1]
    return H, W
