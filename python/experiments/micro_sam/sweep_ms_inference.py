from __future__ import annotations
"""Parameter sweep for out-of-box micro-sam automatic instance segmentation.
Supports both AMG and AIS post-processing sweeps while reusing pre-resized inputs.
"""

import argparse
import itertools
import json
import os
import random
import sys
from datetime import datetime
from math import pi, sqrt
from pathlib import Path
from typing import Any, Optional, Sequence
from hashlib import md5

import numpy as np
import pandas as pd
import torch
from skimage.segmentation import relabel_sequential

from micro_sam.automatic_segmentation import (
    automatic_instance_segmentation,
    get_predictor_and_segmenter,
)

# Reproducibility
random.seed(43210)
np.random.seed(43210)

# Keep consistent with sweep_cpsam_inference.py
MINSIZE_FRAC_AREA = float(0.4)
MICRO_SAM_AVG_DIAMETER_PX = float(30.0)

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
from ms_utils import to_ais_format  # noqa: E402
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg  # noqa: E402
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95  # noqa: E402


def _parse_float_grid(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]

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


def _parse_hw_grid(raw: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for tok in raw.split(","):
        tok = tok.strip().lower().replace("(", "").replace(")", "")
        if not tok:
            continue
        parts = tok.split("x") if "x" in tok else tok.split(":")
        if len(parts) != 2:
            raise ValueError(f"Could not parse shape token '{tok}'. Use HxW, e.g. 256x256")
        out.append((int(parts[0]), int(parts[1])))
    return out

def _make_combo_tag(mode: str, params: dict[str, Any], rel_scale: float) -> str:
    pieces = [f"mode_{mode}", f"rel_scale_{rel_scale}"]
    for k, v in sorted(params.items()):
        if isinstance(v, tuple):
            sval = f"{v[0]}x{v[1]}"
        else:
            sval = str(v)
        pieces.append(f"{k}_{sval}")
    return "_".join(pieces)

def _combo_uid(mode: str, rel_scale: float, params: dict[str, Any]) -> str:
    payload = {
        "mode": mode,
        "rel_scale": rel_scale,
        "params": {k: params[k] for k in sorted(params.keys())},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return md5(raw.encode("utf-8")).hexdigest()

def _checkpoint_paths(
    output_dir: Path,
    split: str,
    worker_rank: int,
    num_workers: int,
) -> tuple[Path, Path]:
    suffix = "" if num_workers == 1 else f"_w{worker_rank}of{num_workers}"
    state_path = output_dir / f"micro_sam_oob_{split}_checkpoint{suffix}.json"
    csv_path = output_dir / f"micro_sam_oob_{split}_checkpoint{suffix}.csv"
    return state_path, csv_path

def _load_resume_state(state_path: Path) -> set[str]:
    if not state_path.exists():
        return set()
    with open(state_path, "r") as f:
        payload = json.load(f)
    done = payload.get("completed_combo_uids", [])
    return set(str(x) for x in done)

def _save_resume_state(state_path: Path, completed_combo_uids: set[str]) -> None:
    payload = {
        "completed_combo_uids": sorted(completed_combo_uids),
        "n_completed": len(completed_combo_uids),
    }
    with open(state_path, "w") as f:
        json.dump(payload, f, indent=2)

def _append_checkpoint_csv(csv_path: Path, df: pd.DataFrame) -> None:
    if df.empty:
        return
    write_header = not csv_path.exists()
    df.to_csv(csv_path, mode="a", index=False, header=write_header)


def _amg_param_grid(args: argparse.Namespace) -> list[dict[str, Any]]:
    grid: list[dict[str, Any]] = []
    for (
        points_per_side,
        tile_shape,
        halo,
        pred_iou_thresh,
        stability_score_thresh,
        box_nms_thresh,
        crop_nms_thresh
        ) in itertools.product(
        args.points_per_side,
        args.tile_shape,
        args.halo,
        args.pred_iou_thresh,
        args.stability_score_thresh,
        args.box_nms_thresh,
        args.crop_nms_thresh
        ):
        grid.append(
            {
                "points_per_side": points_per_side,
                "tile_shape": tile_shape,
                "halo": halo,
                "pred_iou_thresh": pred_iou_thresh,
                "stability_score_thresh": stability_score_thresh,
                "box_nms_thresh": box_nms_thresh,
                "crop_nms_thresh": crop_nms_thresh
                }
        )
    return grid


def _ais_param_grid(args: argparse.Namespace) -> list[dict[str, Any]]:
    grid: list[dict[str, Any]] = []
    for (
        tile_shape,
        halo,
        center_distance_threshold,
        boundary_distance_threshold,
        foreground_threshold,
        distance_smoothing,
        foreground_smoothing,
    ) in itertools.product(
        args.tile_shape,
        args.halo,
        args.center_distance_threshold,
        args.boundary_distance_threshold,
        args.foreground_threshold,
        args.distance_smoothing,
        args.foreground_smoothing,
    ):
        grid.append(
            {
                "tile_shape": tile_shape,
                "halo": halo,
                "center_distance_threshold": center_distance_threshold,
                "boundary_distance_threshold": boundary_distance_threshold,
                "foreground_threshold": foreground_threshold,
                "distance_smoothing": distance_smoothing,
                "foreground_smoothing": foreground_smoothing,
            }
        )
    return grid


def _evaluate_combo(
    *,
    predictor,
    segmenter,
    data: Sequence[np.ndarray],
    labels: Sequence[np.ndarray],
    cht_masks: Optional[Sequence[np.ndarray]],
    image_paths: Sequence[str],
    og_hw: Sequence[tuple[int, int]],
    mode: str,
    params: dict[str, Any],
    min_size: int,
    med_cell_area: float,
    p95_area: float,
    iou_thresholds: Sequence[float],
    no_cht: bool,
    pred_save_dir: Optional[Path],
    rel_scale: float,
    use_calculated_min_size_in_generate: bool,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []

    tile_shape = params["tile_shape"]
    halo = params["halo"]
    generate_kwargs = {
        k: v for k, v in params.items() if k not in {"tile_shape", "halo"}
    }
    if mode == "amg":
        # AMG exposes `min_mask_region_area` in generate kwargs.
        generate_kwargs["min_mask_region_area"] = int(min_size)

    spec_save_dir = None
    if pred_save_dir is not None:
        spec_save_dir = pred_save_dir / _make_combo_tag(mode=mode, params=params, rel_scale=rel_scale)

    for idx, img in enumerate(data):
        pred = automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            input_path=to_ais_format(img),
            ndim=2,
            tile_shape=tile_shape,
            halo=halo,
            verbose=False,
            **generate_kwargs,
        ).astype(np.int32, copy=False)

        pred, _, _ = relabel_sequential(pred)

        apply_post_min_size = (min_size > 0) and not (
            use_calculated_min_size_in_generate and mode == "amg"
        )
        if apply_post_min_size:
            ids, counts = np.unique(pred, return_counts=True)
            drop_ids = ids[(ids != 0) & (counts < min_size)]
            if drop_ids.size > 0:
                pred[np.isin(pred, drop_ids)] = 0
                pred, _, _ = relabel_sequential(pred)

        this_cht = cht_masks[idx] if (cht_masks is not None and not no_cht) else None
        if this_cht is not None:
            pred = pred * (np.asarray(this_cht) > 0).astype(pred.dtype)
            pred, _, _ = relabel_sequential(pred)

        metric_extras = {
            "mode": mode,
            "rel_scale": rel_scale,
            "min_size": min_size,
            **params,
        }

        metric_df, _, _ = compare_instance_seg(
            y_pred=pred,
            img=img,
            mask=labels[idx],
            image_path=image_paths[idx],
            cht_binary=this_cht,
            thresholds=list(iou_thresholds),
            epoch=0,
            train_test="test",
            cellprob_thresholds=None,
            med_cell_area=med_cell_area,
            ninety_five_perc_area=p95_area,
            save_prob_maps=False,
            save_fps_dir=None,
            metric_extras=metric_extras,
            ap_region_mask=cht_masks[idx] if cht_masks is not None else None,
        )
        rows.append(metric_df)

        if spec_save_dir is not None:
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


def _load_preprocessed_split(
    *,
    split_dir: Path,
    rgb_to_grey: str,
    final_hw: Optional[int],
    scale_factor: Optional[float],
    crop_to_cht_bbox: bool,
    cht_bbox_halo: int,
) -> tuple[
    Sequence[np.ndarray],
    Sequence[np.ndarray],
    Sequence[np.ndarray],
    Sequence[str],
    Sequence[tuple[int, int]],
    float,
    float,
    int,
]:
    data, labels, cht_masks, image_paths, og_hw = build_dir_lists(
        test_dir=split_dir,
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        model_family="micro_sam",
        axis="HWC",
        squeeze_img=True,
        return_cht_seg=True,
        return_img_paths=True,
        return_og_hw=True,
        crop_to_cht_bbox_flag=crop_to_cht_bbox,
        cht_bbox_halo=cht_bbox_halo,
    )

    med_area, p95_area = calc_med_cell_p95(
        mask=labels,
        med_cell_area=None,
        ninety_five_perc_area=None,
    )
    min_size = max(4, int(round(MINSIZE_FRAC_AREA * float(med_area))))

    return data, labels, cht_masks, image_paths, og_hw, med_area, p95_area, min_size


def run_sweep(args: argparse.Namespace):
    if args.num_workers < 1:
        raise ValueError(f"--num_workers must be >= 1, got {args.num_workers}")
    if args.worker_rank < 0 or args.worker_rank >= args.num_workers:
        raise ValueError(
            f"--worker_rank must be in [0, num_workers-1], got rank={args.worker_rank}, num_workers={args.num_workers}"
        )
    if args.max_combos_per_mode is not None and args.max_combos_per_mode < 1:
        raise ValueError(f"--max_combos_per_mode must be >=1 when set, got {args.max_combos_per_mode}")

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU detected for micro-sam sweep.")

    no_cht = bool(args.no_cht)
    input_dir = Path(args.input_dir).expanduser().resolve()
    split_dir = input_dir / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory missing: {split_dir}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_state_path, ckpt_csv_path = _checkpoint_paths(
        output_dir=output_dir,
        split=args.split,
        worker_rank=args.worker_rank,
        num_workers=args.num_workers,
    )
    completed_combo_uids = _load_resume_state(ckpt_state_path) if args.resume else set()

    pred_save_dir = None
    if args.pred_save_dir is not None:
        pred_save_dir = Path(args.pred_save_dir).expanduser().resolve() / args.split
        pred_save_dir.mkdir(parents=True, exist_ok=True)

    # Estimate baseline diameter from raw labels at split-level.
    seg_paths = list_files_by_name_suffix(
        split_dir,
        include_suffixes=("_seg.npy",),
        exclude_suffixes=("_inst.npy", "_probs.npy"),
        recursive=False,
    )
    seg_npys = [_load_seg_npy(p) for p in seg_paths]
    med_area_base, _ = calc_med_cell_p95(
        mask=seg_npys,
        med_cell_area=None,
        ninety_five_perc_area=None,
    )
    est_diam_px = 2.0 * sqrt(float(med_area_base) / pi)

    # Cache preprocessed data so resize/cropping runs only once per scale.
    prep_cache: dict[Optional[float], tuple] = {}
    for rel_scale in args.scale_grid:
        target_diam = None if rel_scale is None else MICRO_SAM_AVG_DIAMETER_PX * float(rel_scale)
        scale_factor = None if target_diam is None else  target_diam / max(est_diam_px, 1e-6)
        prep_cache[rel_scale] = _load_preprocessed_split(
            split_dir=split_dir,
            rgb_to_grey=args.rgb_to_grey,
            final_hw=args.final_hw,
            scale_factor=scale_factor,
            crop_to_cht_bbox=args.crop_to_cht_bbox,
            cht_bbox_halo=args.cht_bbox_halo,
        )

    mode_to_grid: dict[str, list[dict[str, Any]]] = {}
    if args.mode in {"amg", "both"}:
        mode_to_grid["amg"] = _amg_param_grid(args)
    if args.mode in {"ais", "both"}:
        mode_to_grid["ais"] = _ais_param_grid(args)

    # Optional random subsampling to calibrate runtime quickly.
    rng = random.Random(args.combo_seed)
    for mode, grid in list(mode_to_grid.items()):
        if args.max_combos_per_mode is not None and len(grid) > args.max_combos_per_mode:
            mode_to_grid[mode] = rng.sample(grid, args.max_combos_per_mode)

    # Build deterministic unit-of-work list (mode, rel_scale, params).
    work_items: list[tuple[str, Optional[float], dict[str, Any]]] = []
    for mode, combo_grid in mode_to_grid.items():
        for rel_scale in args.scale_grid:
            for params in combo_grid:
                work_items.append((mode, rel_scale, params))
    work_items = sorted(
        work_items,
        key=lambda x: (
            x[0],
            -1.0 if x[1] is None else float(x[1]),
            json.dumps(x[2], sort_keys=True),
        ),
    )

    # Split work so users can launch multiple processes (one per rank).
    sharded_work: list[tuple[str, Optional[float], dict[str, Any]]] = [
        item for idx, item in enumerate(work_items)
        if (idx % args.num_workers) == args.worker_rank
    ]

    per_run_results: list[pd.DataFrame] = []
    for mode, combo_grid in mode_to_grid.items():
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=args.model_type,
            checkpoint=args.checkpoint,
            device="cuda",
            amg=(mode == "amg"),
            is_tiled=True,
        )
        for work_mode, rel_scale, params in sharded_work:
            if work_mode != mode:
                continue
            combo_uid = _combo_uid(mode=work_mode, rel_scale=rel_scale, params=params)
            if combo_uid in completed_combo_uids:
                continue

            (
                data,
                labels,
                cht_masks,
                image_paths,
                og_hw,
                med_area,
                p95_area,
                min_size,
            ) = prep_cache[rel_scale]
            metric_df = _evaluate_combo(
                predictor=predictor,
                segmenter=segmenter,
                data=data,
                labels=labels,
                cht_masks=cht_masks,
                image_paths=image_paths,
                og_hw=og_hw,
                mode=work_mode,
                params=params,
                min_size=min_size,
                med_cell_area=med_area,
                p95_area=p95_area,
                iou_thresholds=args.iou_thresholds,
                no_cht=no_cht,
                pred_save_dir=pred_save_dir,
                rel_scale=rel_scale,
                use_calculated_min_size_in_generate=args.use_calculated_min_size_in_generate,
            )
            metric_df = metric_df.assign(combo_uid=combo_uid, worker_rank=args.worker_rank)
            per_run_results.append(metric_df)

            if args.resume:
                _append_checkpoint_csv(ckpt_csv_path, metric_df)
                completed_combo_uids.add(combo_uid)
                _save_resume_state(ckpt_state_path, completed_combo_uids)

    if not per_run_results:
        raise RuntimeError("No results were produced. Check input split and parameter grids.")

    per_run_df = pd.concat(per_run_results, ignore_index=True)
    stamp = datetime.now().strftime("%m%d%Y_%H%M%S")
    suffix = "" if args.num_workers == 1 else f"_w{args.worker_rank}of{args.num_workers}"
    csv_path = output_dir / f"micro_sam_oob_{args.split}_{stamp}{suffix}.csv"
    per_run_df.to_csv(csv_path, index=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sweep out-of-the-box micro-sam AMG/AIS parameters.")
    p.add_argument("--input_dir", type=str, required=True, help="Dataset root containing split folders.")
    p.add_argument("--split", type=str, default="validation", help="Data split to evaluate (e.g., test, validation).")
    p.add_argument("--output_dir", type=str, required=True, help="Where CSV outputs are written.")
    p.add_argument("--pred_save_dir", type=Path, default=None, help="Save computed masks here with overlap figures")
    p.add_argument("--checkpoint", type=str, default=None, help="Optional finetuned checkpoint for vit_b_lm")
    p.add_argument("--model_type", type=str, default="vit_b_lm")
    p.add_argument("--mode", type=str, default="both", choices=["amg", "ais", "both"])
    p.add_argument(
        "--max_combos_per_mode",
        type=int,
        default=None,
        help="Optional random subsample size per mode for quick calibration runs.",
    )
    p.add_argument("--combo_seed", type=int, default=43210, help="Seed for combo subsampling.")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from per-worker checkpoint state/csv in output_dir.",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Total worker processes for deterministic combo sharding.",
    )
    p.add_argument(
        "--worker_rank",
        type=int,
        default=0,
        help="Worker rank in [0, num_workers-1] for combo sharding.",
    )

    p.add_argument("--rgb_to_grey", type=str, default="pick_red")
    p.add_argument("--final_hw", type=int, default=None)
    p.add_argument(
        "--scale_grid",
        type=_parse_float_or_none_grid,
        default=[None, 0.25, 0.5, 0.75, 1.0, 1.5],
        help='Relative diameter grid around micro-sam average diameter 30px, e.g. "0.75,1.0,1.25"',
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
        action="store_true",
        help="Crop raw + labels to the CHT mask bounding box before resize transforms.",
    )
    p.add_argument(
        "--cht_bbox_halo",
        type=int,
        default=5,
        help="Halo (pixels) added on each side of the CHT bounding box crop.",
    )

    # Shared tiling params
    p.add_argument("--tile_shape", type=_parse_hw_grid, default=[(256, 256), (512, 512)])
    p.add_argument("--halo", type=_parse_hw_grid, default=[(32, 32), (64, 64)])

    # AMG params
    p.add_argument("--points_per_side", type=_parse_int_grid, default=[32, 64])
    p.add_argument("--pred_iou_thresh", type=_parse_float_grid, default=[0.7, 0.8, 0.88])
    p.add_argument("--stability_score_thresh", type=_parse_float_grid, default=[0.85, 0.9, 0.95])
    p.add_argument("--box_nms_thresh", type=_parse_float_grid, default=[0.5, 0.7])
    p.add_argument("--crop_nms_thresh", type=_parse_float_grid, default=[0.5, 0.7])
    # AIS params
    p.add_argument("--center_distance_threshold", type=_parse_float_grid, default=[0.3, 0.5, 0.7])
    p.add_argument("--boundary_distance_threshold", type=_parse_float_grid, default=[0.3, 0.5, 0.7])
    p.add_argument("--foreground_threshold", type=_parse_float_grid, default=[0.3, 0.5, 0.7])
    p.add_argument("--distance_smoothing", type=_parse_float_grid, default=[0.0, 0.5])
    p.add_argument("--foreground_smoothing", type=_parse_float_grid, default=[0.0, 0.5])
    p.add_argument(
        "--use_calculated_min_size_in_generate",
        action="store_true",
        help=(
            "When mode=amg, pass calculated min_size via generate(min_mask_region_area) "
            "instead of applying min-size post-filtering."
        ),
    )
    return p
  
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    run_sweep(args)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
