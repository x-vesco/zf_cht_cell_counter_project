from __future__ import annotations
"""Parameter sweep for out-of-box StarDist instance segmentation.

This script mirrors the Cellpose-SAM sweep workflow and evaluates StarDist
across preprocessing and inference grids, writing per-image metrics to CSV.
"""

import argparse
import itertools
import os
import random
import sys
from datetime import datetime
from math import pi, sqrt
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from csbdeep.utils import normalize
from stardist.models import StarDist2D

# Reproducibility
random.seed(43210)
np.random.seed(43210)

STARDIST_AVG_DIAMETER = 22.0
STARDIST_MIN_EDGE = 256

# prepend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)

# experiments dir
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)

from benchmark_comp.benchmark_utils import (  # noqa: E402
    _load_seg_npy,
    build_dir_lists,
    list_files_by_name_suffix,
    save_val_preds,
)
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg  
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95  

def _select_worker_slice(items: Sequence, num_workers: int, worker_idx: int):
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    if not (0 <= worker_idx < num_workers):
        raise ValueError(f"worker_idx must satisfy 0 <= worker_idx < num_workers (got {worker_idx}, {num_workers})")
    if num_workers == 1:
        return list(items)
    return [item for i, item in enumerate(items) if i % num_workers == worker_idx]

def _configure_tf_gpu_memory_limit(memory_limit_mb: Optional[int]) -> None:
    if memory_limit_mb is None:
        return
    try:
        import tensorflow as tf
    except Exception:
        print("[WARN] TensorFlow import failed; cannot configure stardist_gpu_memory_limit_mb.")
        return

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("[WARN] No TensorFlow GPU detected; cannot configure stardist_gpu_memory_limit_mb.")
        return

    try:
        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=int(memory_limit_mb))],
        )
        print(f"[INFO] Set TensorFlow logical GPU:0 memory limit to {int(memory_limit_mb)} MB.")
    except RuntimeError as exc:
        print(
            "[WARN] Could not set TensorFlow GPU memory limit. "
            "TensorFlow runtime may already be initialized. "
            f"Requested={memory_limit_mb} MB; error={exc}"
        )
    except Exception as exc:
        print(f"[WARN] Failed to configure TensorFlow GPU memory limit ({memory_limit_mb} MB): {exc}")

def make_combo_tag(
    pretrained_model: str,
    rgb_to_grey: str,
    norm_low: float,
    norm_high: float,
    rel_scale: float,
    effective_scale: float,
    nms_thresh: float,
    prob_thresh: float,
) -> str:
    model_tag = pretrained_model.replace("/", "_")
    return (
        f"model_{model_tag}_rgb_{rgb_to_grey}"
        f"_norm_{norm_low}_{norm_high}"
        f"_rels_{rel_scale}_effs_{effective_scale:.4f}"
        f"_nms_{nms_thresh}_prob_{prob_thresh}_preds"
    )

def pad_image_to_min_edge(img: np.ndarray, min_edge: int = STARDIST_MIN_EDGE):
    h, w = img.shape[:2]
    pad_h = max(0, min_edge - h)
    pad_w = max(0, min_edge - w)
    if pad_h == 0 and pad_w == 0:
        return img, (slice(0, h), slice(0, w))
    pad_spec = ((0, pad_h), (0, pad_w)) + ((0, 0),) * (img.ndim - 2)
    padded = np.pad(img, pad_spec, mode="reflect")
    return padded, (slice(0, h), slice(0, w))

def _parse_float_grid(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]

def _parse_float_or_none_grid(raw: str) -> list[Optional[float]]:
    vals: list[Optional[float]] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.lower() in {"none", "null"}:
            vals.append(None)
        else:
            vals.append(float(tok))
    return vals

def _parse_str_grid(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]

def _parse_norm_cutoffs_grid(raw: str) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(
                f"Bad normalize cutoff token '{tok}'. Expected format 'low:high', e.g. '0.5:99'"
            )
        lo_s, hi_s = tok.split(":", 1)
        lo = float(lo_s.strip())
        hi = float(hi_s.strip())
        if not (0.0 <= lo < hi <= 100.0):
            raise ValueError(
                f"Invalid normalize cutoffs {lo}:{hi}; require 0 <= low < high <= 100."
            )
        pairs.append((lo, hi))
    if not pairs:
        raise ValueError("normalize_cutoffs is empty after parsing.")
    return pairs

def _normalize_for_cutoffs(img: np.ndarray, norm_low: float, norm_high: float) -> np.ndarray:
    return normalize(img, norm_low, norm_high, axis=(0, 1)).astype(np.float32, copy=False)

def _infer_split(
    model: StarDist2D,
    data: Sequence[np.ndarray],
    labels: Sequence[np.ndarray],
    cht_masks: Optional[Sequence[np.ndarray]],
    image_paths: Sequence[str],
    og_hw: Sequence[tuple[int, int]],
    *,
    nms_thresh: float,
    prob_thresh: float,
    effective_scale: float,
    norm_low: float,
    norm_high: float,
    iou_thresholds: Sequence[float],
    med_cell_area: float,
    ninety_five_perc_area: float,
    metric_extras: Optional[dict] = None,
    ap_region_mask: Optional[Sequence[np.ndarray]] = None,
    spec_save_dir: Optional[Path] = None,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []

    for idx, img in enumerate(data):
        img_norm = _normalize_for_cutoffs(img, norm_low=norm_low, norm_high=norm_high)
        padded_img, crop_slices = pad_image_to_min_edge(img_norm)

        pred_padded, _ = model.predict_instances(
            padded_img,
            nms_thresh=float(nms_thresh),
            prob_thresh=float(prob_thresh),
            scale=(float(effective_scale), float(effective_scale)),
            n_tiles=model._guess_n_tiles(padded_img),
            show_tile_progress=False,
        )
        pred = pred_padded[crop_slices]

        if cht_masks is not None and cht_masks[idx] is not None:
            pred = pred * (np.asarray(cht_masks[idx]) > 0).astype(pred.dtype)

        metric_df, _, _ = compare_instance_seg(
            y_pred=pred,
            img=img,
            mask=labels[idx],
            image_path=image_paths[idx],
            cht_binary=cht_masks[idx] if cht_masks is not None else None,
            thresholds=list(iou_thresholds),
            epoch=0,
            train_test="test",
            cellprob_thresholds=None,
            med_cell_area=med_cell_area,
            ninety_five_perc_area=ninety_five_perc_area,
            save_prob_maps=False,
            save_fps_dir=None,
            metric_extras=metric_extras,
            ap_region_mask=ap_region_mask[idx],
        )
        rows.append(metric_df)

        save_val_preds(
            preds=[pred],
            img_paths=[image_paths[idx]],
            og_hws=[og_hw[idx]],
            save_dir=spec_save_dir,
            save_overlap=True,
        )

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def run_sweep(args: argparse.Namespace):
    _configure_tf_gpu_memory_limit(args.stardist_gpu_memory_limit_mb)  
    no_cht = bool(args.no_cht)
    input_dir = Path(args.input_dir).expanduser().resolve()
    split_dir = input_dir / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory missing: {split_dir}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_save_dir = None
    if args.pred_save_dir is not None:
        pred_save_dir = Path(args.pred_save_dir).expanduser().resolve() / args.split
        pred_save_dir.mkdir(parents=True, exist_ok=True)

    seg_paths = list_files_by_name_suffix(
        split_dir,
        include_suffixes=("_seg.npy",),
        exclude_suffixes=("_inst.npy", "_probs.npy"),
        recursive=False,
    )
    seg_npys = [_load_seg_npy(p) for p in seg_paths]
    med_area, p95_area = calc_med_cell_p95(
        mask=seg_npys,
        med_cell_area=None,
        ninety_five_perc_area=None,
    )
    est_diam_px = 2.0 * sqrt(float(med_area) / pi)
    diam_to_stardist_scale = float(STARDIST_AVG_DIAMETER / est_diam_px)

    data, labels, cht_masks, image_paths, og_hw = build_dir_lists(
        test_dir=split_dir,
        rgb_to_grey=args.rgb_to_grey_values[0],
        final_hw=args.final_hw,
        scale_factor=None,
        model_family="stardist",
        axis="HWC",
        squeeze_img=True,
        return_cht_seg=True,
        return_img_paths=True,
        return_og_hw=True,
        crop_to_cht_bbox_flag=bool(args.crop_to_cht_bbox),
        cht_bbox_halo=args.cht_bbox_halo,
    )

    combo_grid = list(
        itertools.product(
            args.pretrained_models,
            args.rgb_to_grey_values,
            args.normalize_cutoffs,
            args.scale_grid,
            args.nms_thresh_grid,
            args.prob_thresh_grid,
        )
    )
    worker_combos = _select_worker_slice(
        combo_grid,
        num_workers=args.num_workers,
        worker_idx=args.worker_idx,
    )
    if not worker_combos:
        raise RuntimeError(
            f"No parameter combinations assigned to worker {args.worker_idx}/{args.num_workers}."
        )

    per_run_results: list[pd.DataFrame] = []
    model_cache: dict[str, StarDist2D] = {}
    previous_rgb_to_grey: Optional[str] = None
    for pretrained_model, rgb_to_grey, (norm_low, norm_high), rel_scale, nms_thresh, prob_thresh in worker_combos:
        if pretrained_model not in model_cache:
            model_cache[pretrained_model] = StarDist2D.from_pretrained(pretrained_model)
        model = model_cache[pretrained_model]

        if previous_rgb_to_grey is None or rgb_to_grey != previous_rgb_to_grey:
            data, labels, cht_masks, image_paths, og_hw = build_dir_lists(
                test_dir=split_dir,
                rgb_to_grey=rgb_to_grey,
                final_hw=args.final_hw,
                scale_factor=None,
                model_family="stardist",
                axis="HWC",
                squeeze_img=True,
                return_cht_seg=True,
                return_img_paths=True,
                return_og_hw=True,
                crop_to_cht_bbox_flag=bool(args.crop_to_cht_bbox),
                cht_bbox_halo=args.cht_bbox_halo,
            )
            previous_rgb_to_grey = rgb_to_grey
        effective_scale = 1 if rel_scale is None else rel_scale * diam_to_stardist_scale
        chop_cht_masks = None if no_cht else cht_masks

        spec_save_dir = None
        if pred_save_dir is not None:
            spec_save_dir = pred_save_dir / make_combo_tag(
                pretrained_model=pretrained_model,
                rgb_to_grey=rgb_to_grey,
                norm_low=norm_low,
                norm_high=norm_high,
                rel_scale=rel_scale,
                effective_scale=effective_scale,
                nms_thresh=nms_thresh,
                prob_thresh=prob_thresh,
            )    
        metric_extras = {
            "pretrained_model": pretrained_model,
            "rgb_to_grey": rgb_to_grey,
            "normalize_low": norm_low,
            "normalize_high": norm_high,
            "rel_scale": rel_scale,
            "stardist_base_scale": diam_to_stardist_scale,
            "effective_scale": effective_scale,
            "nms_thresh": nms_thresh,
            "prob_thresh": prob_thresh,
            "stardist_avg_diameter": STARDIST_AVG_DIAMETER,
            "estimated_dataset_diameter": est_diam_px,
            "crop_to_cht_bbox": int(bool(args.crop_to_cht_bbox)),
            "cht_bbox_halo": int(args.cht_bbox_halo),
            "num_workers": args.num_workers,
            "worker_idx": args.worker_idx,
            "stardist_gpu_memory_limit_mb": args.stardist_gpu_memory_limit_mb,
        }

        metric_df = _infer_split(
            model=model,
            data=data,
            labels=labels,
            cht_masks=chop_cht_masks,
            image_paths=image_paths,
            og_hw=og_hw,
            nms_thresh=nms_thresh,
            prob_thresh=prob_thresh,
            effective_scale=effective_scale,
            norm_low=norm_low,
            norm_high=norm_high,
            iou_thresholds=args.iou_thresholds,
            med_cell_area=med_area,
            ninety_five_perc_area=p95_area,
            metric_extras=metric_extras,
            ap_region_mask=cht_masks,
            spec_save_dir=spec_save_dir,
        )
        per_run_results.append(metric_df)
            
    if not per_run_results:
        raise RuntimeError("No results were produced. Check input split and parameter grids.")

    per_run_df = pd.concat(per_run_results, ignore_index=True)
    stamp = datetime.now().strftime("%m%d%Y_%H%M%S")
    csv_path = output_dir / f"stardist_oob_{args.split}_w{args.worker_idx}of{args.num_workers}_{stamp}.csv"
    per_run_df.to_csv(csv_path, index=False)
    print(f"[INFO] wrote sweep metrics to: {csv_path}")

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sweep out-of-the-box StarDist parameters.")
    p.add_argument("--input_dir", type=str, required=True, help="Dataset root containing split folders.")
    p.add_argument("--split", type=str, default="validation", help="Data split to evaluate (e.g., test, validation).")
    p.add_argument("--output_dir", type=str, required=True, help="Where CSV outputs are written.")
    p.add_argument(
        "--pretrained_models",
        type=_parse_str_grid,
        default=["2D_versatile_fluo", "2D_paper_dsb2018"],
        help='Comma list of StarDist pretrained models, e.g. "2D_versatile_fluo,2D_paper_dsb2018"',
    )
    p.add_argument("--final_hw", type=int, default=None)
    p.add_argument("--pred_save_dir", type=Path, default=None, help="Save computed masks here with overlap figures")

    p.add_argument(
        "--rgb_to_grey_values",
        type=_parse_str_grid,
        default=["pick_red", "rep_red"],
        help='Comma list, e.g. "pick_red,rep_red"',
    )
    p.add_argument(
        "--normalize_cutoffs",
        type=_parse_norm_cutoffs_grid,
        default=[(0.0, 99.0), (0.5, 99.0), (1.0, 99.8)],
        help='Comma list of lower:upper percentile pairs, e.g. "0:99,0.5:99,1:99.8"',
    )
    p.add_argument(
        "--scale_grid",
        type=_parse_float_or_none_grid,
        default=[None, 0.25, 0.5, 1.0, 1.5],
        help='Relative scale grid around StarDist average diameter (22 px), e.g. "0.75,1.0,1.25"',
    )
    p.add_argument(
        "--nms_thresh_grid",
        type=_parse_float_grid,
        default=[0.3, 0.4, 0.5],
        help='Comma list, e.g. "0.3,0.4,0.5"',
    )
    p.add_argument(
        "--prob_thresh_grid",
        type=_parse_float_grid,
        default=[0.3, 0.4, 0.5],
        help='Comma list, e.g. "0.3,0.4,0.5"',
    )
    p.add_argument(
        "--iou_thresholds",
        type=lambda x: [float(v.strip()) for v in x.split(",") if v.strip()],
        default=[0.25, 0.5, 0.75],
        help='Comma list, e.g. "0.25,0.5,0.75"',
    )
    p.add_argument(
        "--no_cht",
        type=int,
        choices=[0, 1],
        default=1,
        help="1=True, 0=False",
    )
    p.add_argument(
        "--crop_to_cht_bbox",
        type=int,
        choices=[0, 1],
        default=0,
        help="1=True, 0=False; crop images/masks to CHT bbox before inference/eval.",
    )
    p.add_argument(
        "--cht_bbox_halo",
        type=int,
        default=5,
        help="Padding (pixels) added around the CHT bbox when crop_to_cht_bbox=1.",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of independent workers splitting parameter combinations.",
    )
    p.add_argument(
        "--worker_idx",
        type=int,
        default=0,
        help="Zero-based worker index in [0, num_workers).",
    )
    p.add_argument(
        "--stardist_gpu_memory_limit_mb",
        type=int,
        default=None,
        help="Optional TensorFlow logical-device memory cap (MB) for GPU:0.",
    )    
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    run_sweep(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
