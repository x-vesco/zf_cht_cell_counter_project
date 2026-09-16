from __future__ import annotations
"""Parameter sweep for outofbox Cellpose-SAM instance segmentation.
This script evaluates Cellpose-SAM across preprocessing and inference grids and
writes per-image and per-setting metrics to CSV.
"""
import argparse
import itertools
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence
from math import sqrt, pi
import numpy as np
import pandas as pd
from cellpose import core, io, models

# Reproducibility
random.seed(43210)
np.random.seed(43210)

## hyperperam chosen should not be below 0.4*med_cell_area
MINSIZE_FRAC_AREA=float(0.4)

# prepend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)

# experiments dir
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)

from benchmark_comp.benchmark_utils import (
  build_dir_lists,
  make_manifest, 
  save_run_bundle,
  save_val_preds,
  annot_agree_recreate,
  list_files_by_name_suffix,
  _load_seg_npy,
)
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95

def make_combo_tag(rgb_to_grey, goal_diam, flow_threshold, cellprob_threshold, niter):
    return f"rgb_{rgb_to_grey}_gdf_{goal_diam}_ft_{flow_threshold}_ct_{cellprob_threshold}_ni_{niter}_preds"

def _select_worker_slice(items: Sequence, num_workers: int, worker_idx: int):
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    if not (0 <= worker_idx < num_workers):
        raise ValueError(f"worker_idx must satisfy 0 <= worker_idx < num_workers (got {worker_idx}, {num_workers})")
    if num_workers == 1:
        return list(items)
    return [item for i, item in enumerate(items) if i % num_workers == worker_idx]
  
def _parse_float_or_none_grid(raw: str) -> list[Optional[float]]:
    vals: list[Optional[float]] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if tok.lower() in {"none", "null"}:
            vals.append(None)
        else:
            vals.append(float(tok))
    return vals

def _parse_int_grid(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]

def _infer_split(
    model: models.CellposeModel,
    data: Sequence[np.ndarray],
    labels: Sequence[np.ndarray],
    cht_masks: Optional[Sequence[np.ndarray]],
    image_paths: Sequence[str],
    og_hw: Sequence[tuple[int, int]],
    *,
    flow_threshold: float,
    cellprob_threshold: float,
    niter: int,
    min_size: int,
    diameter: Optional[float],
    iou_thresholds: Sequence[float],
    med_cell_area: float = 9,
    ninety_five_perc_area: float = 18,
    metric_extras: Optional[dict] = None,
    ap_region_mask: Optional[Sequence[np.ndarray]] = None,
    spec_save_dir: Optional[Path] = None,
    ) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []

    for idx, img in enumerate(data):
        pred, _, _ = model.eval(
            img,
            min_size=min_size,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            niter=niter,
            diameter=diameter,
        )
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
    io.logger_setup()
    if core.use_gpu() is False:
        raise RuntimeError("No GPU detected for Cellpose-SAM sweep.")
    
    ## do not just evaludate predictions in cht -- no_cht means eval everywhere
    no_cht = bool(args.no_cht)
    input_dir = Path(args.input_dir).expanduser().resolve()
    split_dir = input_dir / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory missing: {split_dir}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.pred_save_dir is not None:
        pred_save_dir = Path(args.pred_save_dir).expanduser().resolve() / args.split
        pred_save_dir.mkdir(parents=True, exist_ok=True)
    else:
        pred_save_dir = None

    model = models.CellposeModel(gpu=True)

    combo_grid = list(
        itertools.product(
            args.scale_grid,
            args.flow_threshold_grid,
            args.cellprob_threshold_grid,
            args.niter_grid,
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
    for rel_scale, flow_threshold, cellprob_threshold, niter in worker_combos:
      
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
        used_diam = None if rel_scale is None else est_diam_px / rel_scale
        min_size = max(4, int(round(MINSIZE_FRAC_AREA * float(med_area))))

        data, labels, cht_masks, image_paths, og_hw = build_dir_lists(
            test_dir=split_dir,
            rgb_to_grey=args.rgb_to_grey,
            final_hw=args.final_hw,
            scale_factor=args.scale_factor,
            model_family="cellpose_sam",
            axis="HWC",
            squeeze_img=True,
            return_cht_seg=True,
            return_img_paths=True,
            return_og_hw=True,
            crop_to_cht_bbox_flag=args.crop_to_cht_bbox,
            cht_bbox_halo=args.cht_bbox_halo,
        )
        
        chop_cht_masks = None if no_cht else cht_masks
        spec_save_dir = (
            None
            if pred_save_dir is None
            else pred_save_dir / make_combo_tag(
                args.rgb_to_grey,
                used_diam,
                flow_threshold,
                cellprob_threshold,
                niter,
            )
        )
        metric_extras = {
            "rgb_to_grey": args.rgb_to_grey,
            "diameter": used_diam,
            "rel_scale": rel_scale,
            "flow_threshold": flow_threshold,
            "cellprob_threshold": cellprob_threshold,
            "niter": niter,
            "num_workers": args.num_workers,
            "worker_idx": args.worker_idx,
        }

        metric_df = _infer_split(
            model=model,
            data=data,
            labels=labels,
            cht_masks=chop_cht_masks,
            image_paths=image_paths,
            og_hw=og_hw,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            niter=niter,
            min_size=min_size,
            diameter=used_diam,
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
    csv_path = output_dir / f"cellpose_sam_oob_{args.split}_w{args.worker_idx}of{args.num_workers}_{stamp}.csv"
    per_run_df.to_csv(csv_path, index=False)
            
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sweep out-of-the-box Cellpose-SAM parameters.")
    p.add_argument("--input_dir", type=str, required=True, help="Dataset root containing split folders.")
    p.add_argument("--split", type=str, default="validation", help="Data split to evaluate (e.g., test, validation).")
    p.add_argument("--output_dir", type=str, required=True, help="Where CSV outputs are written.")
    p.add_argument("--rgb_to_grey", type=str, default="pick_red")
    p.add_argument("--final_hw", type=int, default=None)
    p.add_argument("--scale_factor", type=float, default=None)
    p.add_argument("--pred_save_dir", type=Path, default=None, help = "Save computed masks here with overlap figures")
    p.add_argument(
        "--scale_grid",
        type=_parse_float_or_none_grid,
        default=[None, 0.25, 0.5, 0.75, 1.0, 1.5],
        help='Relative scale grid around Cellpose average diameter (30 px), e.g. "0.75,1.0,1.25, 1.5, 2 (None: automatically detect)"',
    )
    p.add_argument(
        "--flow_threshold_grid",
        type=_parse_float_or_none_grid,
        default=[0.2, 0.4, 0.6, 0.8],
        help='Comma list, e.g. "0.2,0.4,0.6,0.8"',
    )
    p.add_argument(
        "--cellprob_threshold_grid",
        type=_parse_float_or_none_grid,
        default=[-1.0, -0.5, -0.25, 0.0],
        help='Comma list, e.g. "-1, -0.5, -0.25, 0, 0.5"',
    )
    p.add_argument(
        "--niter_grid",
        type=_parse_int_grid,
        default=[0, 1000, 2000],
        help='Comma list, e.g. "0, 1000, 2000"',
    )
    p.add_argument(
        "--iou_thresholds",
        type=lambda x: [float(v.strip()) for v in x.split(",") if v.strip()],
        default=[0.25, 0.5, 0.75],
        help='Comma list, e.g. "0.25, 0.5, 0.75"',
    )
    p.add_argument(
        "--no_cht",
        type=int,
        choices=[0, 1],
        default=1,
        help="1=True, 0=False"
    )    
    p.add_argument(
        "--crop_to_cht_bbox",
        action="store_true",
        help="Crop raw + labels to the CHT mask bounding box before resize transforms.",
    )
    p.add_argument(
        "--cht_bbox_halo",
        type=int,
        default=5,
        help="Halo (pixels) added on each side of the CHT bounding box crop.",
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
    return p

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    run_sweep(args)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
