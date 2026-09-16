from __future__ import annotations

import argparse
import json
import sys
import os
import traceback
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from cellpose import models
from skimage.color import label2rgb
from skimage.segmentation import find_boundaries

current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.utils.nd2_io import _require_nd2

def normalize_to_01(x: np.ndarray, low: float = 1.0, high: float = 99.8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo = np.percentile(x, low)
    hi = np.percentile(x, high)
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)

def load_nd2_as_zcyx(nd2_path: Path) -> tuple[np.ndarray, dict[str, int], Any, dict[str, Any]]:
    nd2 = _require_nd2()
    with nd2.ND2File(str(nd2_path)) as f:
        arr = f.asarray()
        sizes = dict(f.sizes)
        voxel_size = f.voxel_size()
        meta = f.metadata

    keys = "".join(sizes.keys())
    if keys == "ZCYX":
        zcyx = arr
    elif keys == "CZYX":
        zcyx = np.moveaxis(arr, 0, 1)
    elif keys == "CYX":
        zcyx = arr[None, ...]
    elif keys == "ZYX":
        zcyx = arr[:, None, ...]
    elif keys == "TCZYX":
        zcyx = np.moveaxis(arr[0], 0, 1)
    elif keys == "TZCYX":
        zcyx = arr[0]
    else:
        raise ValueError(f"Unsupported ND2 axes order {keys!r} for shape {arr.shape}")

    if zcyx.ndim != 4:
        raise ValueError(f"Standardized ZCYX array must be 4D, got {zcyx.shape}")

    print(f"[INFO] file={nd2_path.name} sizes={sizes} raw_shape={arr.shape} zcyx_shape={zcyx.shape} voxel_size={voxel_size}", flush=True)
    return zcyx, sizes, voxel_size, {"raw_shape": list(arr.shape), "sizes_keys": keys, "metadata": str(meta)}

def save_mask_zyx(mask: np.ndarray, out_path: Path) -> None:
    dtype = np.uint32 if int(mask.max()) > np.iinfo(np.uint16).max else np.uint16
    tifffile.imwrite(out_path, mask.astype(dtype, copy=False), metadata={"axes": "ZYX"})

def make_overlay(raw_2d: np.ndarray, labels_2d: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    raw_norm = normalize_to_01(raw_2d)
    overlay = label2rgb(labels_2d, image=raw_norm, bg_label=0, alpha=alpha)
    boundaries = find_boundaries(labels_2d, mode="outer")
    overlay[boundaries] = np.array([1.0, 1.0, 0.0], dtype=np.float32)
    return overlay

def _save_overlay_png(raw_2d: np.ndarray, labels_2d: np.ndarray, out_path: Path, title: str) -> None:
    ov = make_overlay(raw_2d, labels_2d)
    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    ax.imshow(ov)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def save_z_montage_preview(vol: np.ndarray, masks: np.ndarray, out_path: Path, n_slices: int = 8) -> None:
    z = vol.shape[0]
    idx = np.linspace(0, z - 1, num=min(n_slices, z), dtype=int)
    cols = 4
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, z_i in zip(axes, idx):
        ax.imshow(make_overlay(vol[z_i], masks[z_i]))
        ax.set_title(f"z={z_i}")
        ax.axis("off")
    for ax in axes[len(idx):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_napari_script(sample_dir: Path) -> None:
    txt = '''from pathlib import Path
import napari
import tifffile as tiff

base = Path(__file__).resolve().parent
sample = base.name
raw_path = base / "raw" / f"{sample}_raw_ZCYX.ome.tif"
viewer = napari.Viewer()
if raw_path.exists():
    raw = tiff.imread(raw_path)
    viewer.add_image(raw, channel_axis=1, name="raw_ZCYX")
for mask_path in sorted((base / "masks").glob("*_cpsam_3d_*_masks_ZYX.tif")):
    viewer.add_labels(tiff.imread(mask_path), name=mask_path.stem)
napari.run()
'''
    (sample_dir / "open_in_napari.py").write_text(txt)

def _voxel_float(voxel_size: Any, attr: str) -> float | None:
    value = getattr(voxel_size, attr, None)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def infer_anisotropy(voxel_size: Any) -> float | None:
    z = _voxel_float(voxel_size, "z")
    y = _voxel_float(voxel_size, "y")
    x = _voxel_float(voxel_size, "x")
    xy_values = [v for v in (x, y) if v is not None and v > 0]
    if z is None or z <= 0 or not xy_values:
        return None
    return z / float(np.mean(xy_values))

def prepare_cpsam_3d_input(vol_zyx: np.ndarray, normalize: bool, args: argparse.Namespace) -> np.ndarray:
    """Return a Cellpose-SAM compatible 3D input shaped Z, Y, X, 3.

    Cellpose-SAM v4 ignores the old channel selector and consumes the first three
    channels. For channel-wise fluorescence segmentation, put the selected channel
    in slot 0 and pad the remaining two network channels with zeros.
    """
    vol = normalize_to_01(vol_zyx, args.norm_low, args.norm_high) if normalize else np.asarray(vol_zyx)
    vol = vol.astype(np.float32, copy=False)
    return np.stack((vol, np.zeros_like(vol), np.zeros_like(vol)), axis=-1)

def process_nd2_file(nd2_path: Path, args: argparse.Namespace, model: models.CellposeModel) -> None:
    sample = nd2_path.stem
    sample_dir = args.output_dir / sample
    raw_dir, masks_dir, previews_dir = sample_dir / "raw", sample_dir / "masks", sample_dir / "previews"
    for d in (sample_dir, raw_dir, masks_dir, previews_dir):
        d.mkdir(parents=True, exist_ok=True)

    status: dict[str, Any] = {"source_nd2": str(nd2_path), "errors": [], "completed_masks": []}
    try:
        zcyx, sizes, voxel_size, extra = load_nd2_as_zcyx(nd2_path)
    except Exception as e:
        status["errors"].append(f"load_failed: {e}")
        (sample_dir / "metadata.json").write_text(json.dumps(status, indent=2))
        raise
      
    channels = args.channels if args.channels else list(range(zcyx.shape[1]))
    anisotropy = infer_anisotropy(voxel_size) if args.anisotropy == "auto" else float(args.anisotropy)    
    status.update({
        "raw_shape": extra["raw_shape"],
        "nd2_sizes": sizes,
        "standardized_axes": "ZCYX",
        "standardized_shape": list(zcyx.shape),
        "voxel_size": {
            "x": str(getattr(voxel_size, "x", None)),
            "y": str(getattr(voxel_size, "y", None)),
            "z": str(getattr(voxel_size, "z", None)),
        },
        "channels_segmented": channels,
        "cellpose_model": "cpsam",
        "do_3D": True,
        "diameter": args.diameter,
        "anisotropy": anisotropy,
        "flow_thresholds": args.flow_thresholds,
        "cellprob_thresholds": args.cellprob_thresholds,
        "niters": args.niters,
        "normalize_modes": args.normalize_modes,
        })

    if args.save_raw:
        raw_path = raw_dir / f"{sample}_raw_ZCYX.ome.tif"
        if args.overwrite or not raw_path.exists():
            tifffile.imwrite(raw_path, zcyx, metadata={"axes": "ZCYX"})

    for ch in channels:
        for flow_th in args.flow_thresholds:
            for cellprob_th in args.cellprob_thresholds:
                for niter in args.niters:
                    for do_norm in args.normalize_modes:
                        tag = f"ft{flow_th:g}_ct{cellprob_th:g}_ni{niter}_{'normT' if do_norm else 'normF'}"
                        run_label = f"channel_{ch}_{tag}"                      
                        try:
                            if ch < 0 or ch >= zcyx.shape[1]:
                                raise ValueError(f"channel {ch} out of bounds for C={zcyx.shape[1]}")
                            vol = zcyx[:, ch, :, :]
                            vol_in = prepare_cpsam_3d_input(vol, do_norm, args)                            
                            mask_path = masks_dir / f"{sample}_ch{ch}_cpsam_3d_{tag}_masks_ZYX.tif"
                            if (not args.overwrite) and mask_path.exists():
                                print(f"[SKIP] {mask_path}", flush=True)
                                status["completed_masks"].append(str(mask_path))         
                                continue
                            print(f"[SEG] {run_label} input_shape={vol_in.shape} anisotropy={anisotropy}", flush=True)                              
                            masks, _, _ = model.eval(
                                vol_in,
                                do_3D=True,
                                channel_axis=-1,
                                z_axis=0,
                                normalize=not do_norm,                                
                                diameter=args.diameter,
                                anisotropy=anisotropy,
                                batch_size=args.batch_size,                                
                                flow_threshold=flow_th,
                                cellprob_threshold=cellprob_th,
                                niter=niter,
                                min_size=args.min_size,                                
                            )
                            masks = np.asarray(masks)
                            if masks.shape != vol.shape:
                                raise ValueError(f"mask shape {masks.shape} != vol shape {vol.shape}")                            
                            save_mask_zyx(masks, mask_path)
                            status["completed_masks"].append(str(mask_path))
                            print(f"[DONE] {mask_path}", flush=True)                            
                            if args.make_previews:
                                _save_overlay_png(vol.max(0), masks.max(0), previews_dir / f"{sample}_ch{ch}_{tag}_maxZ_overlay.png", f"{sample} ch{ch} {tag} max-Z")
                                mid = vol.shape[0] // 2
                                _save_overlay_png(vol[mid], masks[mid], previews_dir / f"{sample}_ch{ch}_{tag}_midZ_overlay.png", f"{sample} ch{ch} {tag} mid-Z={mid}")
                                save_z_montage_preview(vol, masks, previews_dir / f"{sample}_ch{ch}_{tag}_z_montage_overlay.png")
                        except Exception as e:
                            message = f"{run_label}_failed: {e}\n{traceback.format_exc()}"
                            print(f"[ERROR] {message}", file=sys.stderr, flush=True)
                            status["errors"].append(message)

    status["n_completed_masks"] = len(status["completed_masks"])                            
    (sample_dir / "metadata.json").write_text(json.dumps(status, indent=2))
    readme = f"""Sample: {sample}\n\nRaw image:\n  File: raw/{sample}_raw_ZCYX.ome.tif\n  Axes: Z, Channel, Y, X\n\nMasks:\n  File pattern: masks/{sample}_ch*_cpsam_3d_ft*_ct*_ni*_norm*_masks_ZYX.tif\n  Axes: Z, Y, X\n  0 = background\n  Positive integers = predicted 3D cell instances\n  Same label ID across z-slices = same 3D object\n\nImportant:\n  Each selected ND2 channel is segmented independently with Cellpose-SAM in 3D mode.\n  Cellpose-SAM v4 uses the first three input channels rather than the legacy channel selector,\n  so this script passes the selected fluorescence channel plus two zero-filled channels.\n  IDs are not matched across channels.\n\nCellpose settings:\n  Model: cpsam\n  do_3D: True\n  diameter: {args.diameter}\n  anisotropy: {anisotropy}\n  batch_size: {args.batch_size}\n  min_size: {args.min_size}\n  flow_thresholds: {args.flow_thresholds} (not used by Cellpose for true 3D post-processing)\n  cellprob_thresholds: {args.cellprob_thresholds}\n  niters: {args.niters}\n  normalize_modes: {args.normalize_modes}\n\nND2 metadata:\n  Original shape: {extra['raw_shape']}\n  Standardized shape: {list(zcyx.shape)}\n  Voxel size: x={getattr(voxel_size, 'x', None)}, y={getattr(voxel_size, 'y', None)}, z={getattr(voxel_size, 'z', None)}\n  Number of channels: {zcyx.shape[1]}\n  Number of z-slices: {zcyx.shape[0]}\n\nOutputs produced:\n  Completed masks: {len(status['completed_masks'])}\n  Errors: {len(status['errors'])}\n\nVisualization:\n  PNG previews are for human inspection only.\n  TIFF masks should be used for analysis.\n"""
    (sample_dir / "README.txt").write_text(readme)
    write_napari_script(sample_dir)

    if status["errors"] and not args.keep_going:
        raise RuntimeError(f"{sample}: {len(status['errors'])} Cellpose-SAM run(s) failed; see {sample_dir / 'metadata.json'}")
    if not status["completed_masks"]:
        raise RuntimeError(f"{sample}: no masks were produced; see {sample_dir / 'metadata.json'}")
      
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ND2 -> channel-wise 3D Cellpose-SAM segmentation + previews")
    p.add_argument("--nd2_path", type=Path)
    p.add_argument("--input_dir", type=Path)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--channels", type=int, nargs="*", default=[1, 2, 3, 4],
                   help="0-based ND2 channel indices to segment (default: 1 2 3 4).")
    p.add_argument("--diameter", type=float, default=None)
    p.add_argument("--anisotropy", default="auto",
                   help="3D z/xy anisotropy passed to Cellpose; use 'auto' to infer from ND2 voxel size (default).")
    p.add_argument("--batch_size", type=int, default=8,
                   help="Cellpose tile batch size for GPU inference (increase if GPU memory allows).")
    p.add_argument("--min_size", type=int, default=15,
                   help="Discard predicted ROIs below this many voxels/pixels.")    
    p.add_argument("--flow_thresholds", type=float, nargs="*", default=[0.4, 0.8])
    p.add_argument("--cellprob_thresholds", type=float, nargs="*", default=[0.0, -0.5])
    p.add_argument("--niters", type=int, nargs="*", default=[0, 200])
    p.add_argument("--norm_low", type=float, default=1.0)
    p.add_argument("--norm_high", type=float, default=99.8)
    p.add_argument("--normalize_modes", nargs="*", default=["true", "false"],
                   help="List of normalize modes to test: true/false (default: both)")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--save_raw", action="store_true")
    p.add_argument("--make_previews", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--keep_going", action="store_true",
                   help="Write metadata and continue even if one or more parameter combinations fail.")    
    args = p.parse_args()
    norm_modes = []
    for v in args.normalize_modes:
        vlow = str(v).strip().lower()
        if vlow in {"1", "true", "t", "yes", "y"}:
            norm_modes.append(True)
        elif vlow in {"0", "false", "f", "no", "n"}:
            norm_modes.append(False)
        else:
            raise ValueError(f"Invalid normalize mode {v!r}; use true/false")
    args.normalize_modes = list(dict.fromkeys(norm_modes))
    if args.anisotropy != "auto":
        anisotropy = float(args.anisotropy)
        if anisotropy <= 0:
            raise ValueError("--anisotropy must be positive or 'auto'")
        args.anisotropy = str(anisotropy)    
    return args


def main() -> None:
    args = parse_args()
    if not args.nd2_path and not args.input_dir:
        raise ValueError("Provide --nd2_path or --input_dir")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    nd2_files = [args.nd2_path] if args.nd2_path else sorted(args.input_dir.glob("*.nd2"))
    if not nd2_files:
        raise ValueError("No ND2 files found")

    model = models.CellposeModel(gpu=args.gpu, pretrained_model="cpsam")
    run_log = {"args": vars(args), "files": [str(p) for p in nd2_files]}
    (args.output_dir / "run_log.json").write_text(json.dumps(run_log, indent=2, default=str))
    print(f"[INFO] Cellpose device={getattr(model, 'device', None)} gpu={getattr(model, 'gpu', None)}", flush=True)
    if args.gpu and not getattr(model, "gpu", False):
        raise RuntimeError("--gpu was requested, but Cellpose did not acquire a CUDA/MPS GPU device")
      
    for pth in nd2_files:
        print(f"[RUN] {pth}", flush=True)
        process_nd2_file(Path(pth), args, model)


if __name__ == "__main__":
    main()
