from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from cellpose import models
from skimage.color import label2rgb
from skimage.segmentation import find_boundaries
import sys
import os

current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, "..", "..", "zf_cht_cell_counter", "src"))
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
    elif keys in ("TCZYX", "TZCYX"):
        zcyx = arr[0]
    else:
        raise ValueError(f"Unsupported ND2 axes order {keys!r} for shape {arr.shape}")

    if zcyx.ndim != 4:
        raise ValueError(f"Standardized ZCYX array must be 4D, got {zcyx.shape}")

    print(f"[INFO] file={nd2_path.name} sizes={sizes} raw_shape={arr.shape} zcyx_shape={zcyx.shape} voxel_size={voxel_size}")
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


def process_nd2_file(nd2_path: Path, args: argparse.Namespace, model: models.CellposeModel) -> None:
    sample = nd2_path.stem
    sample_dir = args.output_dir / sample
    raw_dir, masks_dir, previews_dir = sample_dir / "raw", sample_dir / "masks", sample_dir / "previews"
    for d in (sample_dir, raw_dir, masks_dir, previews_dir):
        d.mkdir(parents=True, exist_ok=True)

    status: dict[str, Any] = {"source_nd2": str(nd2_path), "errors": []}
    try:
        zcyx, sizes, voxel_size, extra = load_nd2_as_zcyx(nd2_path)
    except Exception as e:
        status["errors"].append(f"load_failed: {e}")
        (sample_dir / "metadata.json").write_text(json.dumps(status, indent=2))
        return

    channels = args.channels if args.channels else list(range(zcyx.shape[1]))
    status.update({
        "raw_shape": extra["raw_shape"], "nd2_sizes": sizes, "standardized_axes": "ZCYX",
        "standardized_shape": list(zcyx.shape), "voxel_size": {"x": str(getattr(voxel_size, 'x', None)), "y": str(getattr(voxel_size, 'y', None)), "z": str(getattr(voxel_size, 'z', None))},
        "channels_segmented": channels, "cellpose_model": "cpsam", "do_3D": True,
        "diameter": args.diameter, "flow_thresholds": args.flow_thresholds, "cellprob_thresholds": args.cellprob_thresholds, "niters": args.niters, "normalize_modes": args.normalize_modes,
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
                        try:
                            if ch < 0 or ch >= zcyx.shape[1]:
                                raise ValueError(f"channel {ch} out of bounds for C={zcyx.shape[1]}")
                            vol = zcyx[:, ch, :, :]
                            vol_in = normalize_to_01(vol, args.norm_low, args.norm_high) if do_norm else vol
                            norm_tag = "normT" if do_norm else "normF"
                            tag = f"ft{flow_th:g}_ct{cellprob_th:g}_ni{niter}_{norm_tag}"
                            mask_path = masks_dir / f"{sample}_ch{ch}_cpsam_3d_{tag}_masks_ZYX.tif"
                            if (not args.overwrite) and mask_path.exists():
                                print(f"[SKIP] {mask_path}")
                                continue
                            masks, _, _ = model.eval(
                                vol_in,
                                do_3D=True,
                                diameter=args.diameter,
                                flow_threshold=flow_th,
                                cellprob_threshold=cellprob_th,
                                niter=niter,
                            )
                            assert masks.shape == vol.shape, f"mask shape {masks.shape} != vol shape {vol.shape}"
                            save_mask_zyx(masks, mask_path)
                            if args.make_previews:
                                _save_overlay_png(vol.max(0), masks.max(0), previews_dir / f"{sample}_ch{ch}_{tag}_maxZ_overlay.png", f"{sample} ch{ch} {tag} max-Z")
                                mid = vol.shape[0] // 2
                                _save_overlay_png(vol[mid], masks[mid], previews_dir / f"{sample}_ch{ch}_{tag}_midZ_overlay.png", f"{sample} ch{ch} {tag} mid-Z={mid}")
                                save_z_montage_preview(vol, masks, previews_dir / f"{sample}_ch{ch}_{tag}_z_montage_overlay.png")
                        except Exception as e:
                            status["errors"].append(f"channel_{ch}_ft{flow_th}_ct{cellprob_th}_ni{niter}_norm{do_norm}_failed: {e}\n{traceback.format_exc()}")

    (sample_dir / "metadata.json").write_text(json.dumps(status, indent=2))
    readme = f"""Sample: {sample}\n\nRaw image:\n  File: raw/{sample}_raw_ZCYX.ome.tif\n  Axes: Z, Channel, Y, X\n\nMasks:\n  File pattern: masks/{sample}_ch*_cpsam_3d_ft*_ct*_ni*_norm*_masks_ZYX.tif\n  Axes: Z, Y, X\n  0 = background\n  Positive integers = predicted 3D cell instances\n  Same label ID across z-slices = same 3D object\n\nImportant:\n  Each channel segmented independently with Cellpose-SAM in 3D mode.\n  IDs are not matched across channels.\n\nCellpose settings:\n  Model: cpsam\n  do_3D: True\n  diameter: {args.diameter}\n  flow_thresholds: {args.flow_thresholds}\n  cellprob_thresholds: {args.cellprob_thresholds}\n  niters: {args.niters}\n  normalize_modes: {args.normalize_modes}\n\nND2 metadata:\n  Original shape: {extra['raw_shape']}\n  Standardized shape: {list(zcyx.shape)}\n  Voxel size: x={getattr(voxel_size, 'x', None)}, y={getattr(voxel_size, 'y', None)}, z={getattr(voxel_size, 'z', None)}\n  Number of channels: {zcyx.shape[1]}\n  Number of z-slices: {zcyx.shape[0]}\n\nVisualization:\n  PNG previews are for human inspection only.\n  TIFF masks should be used for analysis.\n"""
    (sample_dir / "README.txt").write_text(readme)
    write_napari_script(sample_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ND2 -> channel-wise 3D Cellpose-SAM segmentation + previews")
    p.add_argument("--nd2_path", type=Path)
    p.add_argument("--input_dir", type=Path)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--channels", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    p.add_argument("--diameter", type=float, default=None)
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

    for pth in nd2_files:
        print(f"[RUN] {pth}")
        process_nd2_file(Path(pth), args, model)


if __name__ == "__main__":
    main()
