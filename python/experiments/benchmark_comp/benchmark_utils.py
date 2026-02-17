import numpy as np
import tifffile as tiff
from pathlib import Path
from typing import Optional, Union, Tuple, List
import torch
from torch_em.data.datasets.light_microscopy.neurips_cell_seg import to_rgb
from torch_em.transform.raw import normalize

def _ensure_writable(a: np.ndarray) -> np.ndarray:
    """Make sure numpy arrays passed into torch.from_numpy are writable + contiguous."""
    a = np.asarray(a)
    # torch.from_numpy requires writable; contiguous is also safer/faster
    if (not a.flags.writeable) or (not a.flags["C_CONTIGUOUS"]):
        a = np.array(a, copy=True, order="C")
    return a
  
def _ensure_writable_label(lab: np.ndarray) -> np.ndarray:
    return _ensure_writable(lab)

def _to_8bit(raw: np.ndarray) -> np.ndarray:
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
    x = normalize(x).astype(np.float32, copy=False)
    x = (x * 255.0).astype(np.uint8, copy=False)

    # torch.from_numpy safety
    if (not x.flags.writeable) or (not x.flags["C_CONTIGUOUS"]):
        x = np.array(x, copy=True, order="C")
    return x

def _identity(raw: np.ndarray) -> np.ndarray:
    raw = to_rgb(raw)
    return _ensure_writable(raw)

def _cellpose_raw_trafo(x: np.ndarray) -> np.ndarray:
    r, g, b = x
    assert g.max() != 0

    if r.max() == 0:
        assert b.max() == 0
        x = np.concatenate([g[None]] * 3, axis=0)
    elif r.max() != 0 and g.max() != 0:
        x = np.stack([g, r, np.zeros_like(b)], axis=0)

    x = to_rgb(x)
    return _ensure_writable(x)


def tif_rgb_to_tensor(path: Union[str, Path], device=None, normalize01: bool = True) -> torch.Tensor:
    path = str(Path(path))
    x = tiff.imread(path)                      # (H,W,3) uint8
    x = np.ascontiguousarray(x)
    t = torch.from_numpy(x).permute(2, 0, 1)   # (3,H,W), uint8
    t = t.float()
    if normalize01:
        t = t.div_(255.0)
    if device is not None:
        t = t.to(device, non_blocking=True)
    return t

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
    return y.astype(np.int32, copy=False)

def save_tensor_lists(
    search_dir: Union[str, Path],
    raw_exts: Tuple[str, ...] = (".tif", ".tiff", ".TIF", ".TIFF"),
    seg_suffix: str = "_seg.npy",
    device=None,
) -> Tuple[List[torch.Tensor], List[np.ndarray]]:
    """
    Returns:
      raws:  list of torch tensors (C,H,W) float32 (default normalized to [0,1])
      labels: list of numpy arrays (H,W) int32
    """
    search_dir = Path(search_dir).expanduser().resolve()
    chw_t_raws: List[torch.Tensor] = []
    label_nps: List[np.ndarray] = []

    seg_paths = sorted(search_dir.glob(f"*{seg_suffix}"))

    missing_raw = 0
    for seg_p in seg_paths:
        stem = seg_p.name[:-len(seg_suffix)]  # remove "_seg.npy"

        raw_p: Optional[Path] = None
        for ext in raw_exts:
            cand = search_dir / f"{stem}{ext}"
            if cand.exists():
                raw_p = cand
                break

        if raw_p is None:
            missing_raw += 1
            continue

        chw_t = tif_rgb_to_tensor(raw_p, device=device)
        label_hw_np = _load_seg_npy(seg_p)

        # sanity: mask matches spatial dims
        if label_hw_np.shape != (chw_t.shape[1], chw_t.shape[2]):
            raise ValueError(
                f"Shape mismatch for {stem}: raw {tuple(chw_t.shape)} vs mask {label_hw_np.shape}"
            )

        chw_t_raws.append(chw_t)
        label_nps.append(label_hw_np)

    if len(label_nps) == 0:
        raise RuntimeError(f"No pairs loaded from {search_dir}. Found {len(seg_paths)} seg files; missing_raw={missing_raw}")

    print(
        f"Loaded Dataset: {len(label_nps)} pairs "
        f"(missing_raw={missing_raw}). Example raw={tuple(chw_t_raws[0].shape)} "
        f"mask={label_nps[0].shape}"
    )
    return chw_t_raws, label_nps

