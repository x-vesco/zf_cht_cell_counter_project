## Hybrid StarDist trainer: full train loading + cached test eval + per-image validation eval
from __future__ import print_function, unicode_literals, absolute_import, division

import argparse
import gc
import os
import re
import sys
import time
from math import ceil
from pathlib import Path
from random import sample
from time import gmtime, strftime
from typing import Optional, Union

import numpy as np
import pandas as pd
from csbdeep.utils import normalize
from stardist import calculate_extents, gputools_available, relabel_image_stardist
from stardist.matching import matching_dataset
from stardist.models import Config2D, StarDist2D
from tqdm import tqdm

os.environ.setdefault("MPLBACKEND", "Agg")
try:
    import tensorflow as tf
except ImportError:
    tf = None

## to get correct patches
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.utils.measure_compute import TrainingMetricsTracker, directory_size_bytes

current_dir = os.path.dirname(__file__)
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)
from benchmark_comp.benchmark_utils import (
    annot_agree_recreate,
    build_dir_lists,
    find_diameter_aware_scale_factor,
    relabel_seg,
    save_run_bundle,
    save_val_preds,
)

STARDIST_MIN_EDGE = 256

def gc_collect():
    gc.collect()

def normalize_stardist_image(img: np.ndarray) -> np.ndarray:
    return normalize(img, 1, 99.8, axis=(0, 1)).astype(np.float16, copy=False)

def pad_image_to_min_edge(img: np.ndarray, min_edge: int = STARDIST_MIN_EDGE):
    h, w = img.shape[:2]
    pad_h = max(0, min_edge - h)
    pad_w = max(0, min_edge - w)
    if pad_h == 0 and pad_w == 0:
        return img, (slice(0, h), slice(0, w))
    pad_spec = ((0, pad_h), (0, pad_w)) + ((0, 0),) * (img.ndim - 2)
    padded = np.pad(img, pad_spec, mode="reflect")
    return padded, (slice(0, h), slice(0, w))


def pad_pair_to_min_edge(img: np.ndarray, seg: np.ndarray, min_edge: int = STARDIST_MIN_EDGE):
    h, w = img.shape[:2]
    pad_h = max(0, min_edge - h)
    pad_w = max(0, min_edge - w)
    if pad_h == 0 and pad_w == 0:
        return img, seg
    img_pad_spec = ((0, pad_h), (0, pad_w)) + ((0, 0),) * (img.ndim - 2)
    seg_pad_spec = ((0, pad_h), (0, pad_w))
    return np.pad(img, img_pad_spec, mode="reflect"), np.pad(seg, seg_pad_spec, mode="constant")

def build_tfdata_from_cached_records(cached_records):
    if tf is None:
        raise RuntimeError("TensorFlow is required for tf.data pipeline but is not available.")

    img_paths = [rec["img_cache"] for rec in cached_records]
    seg_paths = [rec["seg_cache"] for rec in cached_records]
    cht_paths = [rec["cht_cache"] for rec in cached_records]
    src_paths = [rec["path"] for rec in cached_records]
    og_h = [int(rec["og_hw"][0]) for rec in cached_records]
    og_w = [int(rec["og_hw"][1]) for rec in cached_records]

    ds = tf.data.Dataset.from_tensor_slices(
        {
            "img_path": img_paths,
            "seg_path": seg_paths,
            "cht_path": cht_paths,
            "src_path": src_paths,
            "og_h": og_h,
            "og_w": og_w,
        }
    )
    
    def _load_numpy(record):
        def _decode_path(value):
            if isinstance(value, (bytes, np.bytes_)):
                return value.decode("utf-8")
            if isinstance(value, str):
                return value
            if isinstance(value, np.ndarray):
                value = value.item()
                if isinstance(value, (bytes, np.bytes_)):
                    return value.decode("utf-8")
                return str(value)
            if hasattr(value, "numpy"):
                value = value.numpy()
                if isinstance(value, (bytes, np.bytes_)):
                    return value.decode("utf-8")
                if isinstance(value, np.ndarray):
                    value = value.item()
                return str(value)
            return str(value)
          
        def _np_loader(ip, sp, cp, sr, hh, ww):
            if hasattr(hh, "numpy"):
                hh = hh.numpy()
            if hasattr(ww, "numpy"):
                ww = ww.numpy()
            img = np.load(_decode_path(ip), mmap_mode="r").astype(np.float16, copy=True)
            seg = np.load(_decode_path(sp), mmap_mode="r").astype(np.uint8, copy=True)
            cht = np.load(_decode_path(cp), mmap_mode="r").astype(np.uint8, copy=True)
            src = _decode_path(sr)
            return img, seg, cht, src, np.int32(hh), np.int32(ww)

        img, seg, cht, src, hh, ww = tf.py_function(
            _np_loader,
            [
                record["img_path"],
                record["seg_path"],
                record["cht_path"],
                record["src_path"],
                record["og_h"],
                record["og_w"],
            ],
            Tout=[tf.float16, tf.uint8, tf.uint8, tf.string, tf.int32, tf.int32],
        )
        src.set_shape([])
        hh.set_shape([])
        ww.set_shape([])
        return img, seg, cht, src, hh, ww

    return ds.map(_load_numpy, num_parallel_calls=tf.data.AUTOTUNE).cache().prefetch(tf.data.AUTOTUNE)

def build_split_cache(
    split_dir: Path,
    cache_root: Path,
    split: str,
    rgb_to_grey: str,
    final_hw: Optional[int],
    scale_factor: Optional[float],
    crop_to_cht_bbox: bool = False,
    cht_bbox_halo: int = 5,    
    remove_empty: bool = True,    
):
    split_dir = Path(split_dir).expanduser().resolve()
    cache_dir = Path(cache_root).expanduser().resolve() / split
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[CACHE] Building cache for split='{split}' from {split_dir}", flush=True)

    records = []
    sample_iter = build_dir_lists(
        test_dir=split_dir,
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        remove_empty=remove_empty,        
        model_family="stardist",        
        axis="HWC",
        squeeze_img=True,
        lazy=True,
        return_cht_seg=True,
        return_img_paths=True,
        return_og_hw=True,
        crop_to_cht_bbox_flag=crop_to_cht_bbox,
        cht_bbox_halo=cht_bbox_halo,        
    )

    for idx, (img, seg, cht, img_path, og_hw) in enumerate(sample_iter):
        if idx % 25 == 0:
            print(f"[CACHE] {split}: processed {idx} samples", flush=True)

        src_path = Path(img_path)
        try:
            rel_src = src_path.resolve().relative_to(split_dir)
            rel_no_suffix = rel_src.with_suffix("")
            cache_stem = "__".join(rel_no_suffix.parts)
        except Exception:
            cache_stem = src_path.stem
        cache_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", cache_stem).strip("._")
        if not cache_stem:
            cache_stem = f"sample_{idx:06d}"

        base_name = f"{idx:06d}_{cache_stem}"
        img_cache = cache_dir / f"{base_name}_img.npy"
        seg_cache = cache_dir / f"{base_name}_seg.npy"
        cht_cache = cache_dir / f"{base_name}_cht.npy"

        if not img_cache.exists():
            np.save(img_cache, img.astype(np.float16, copy=False))
        if not seg_cache.exists():
            seg_rel = relabel_seg([seg])[0]
            np.save(seg_cache, seg_rel.astype(np.uint8, copy=False))
        if not cht_cache.exists():
            np.save(cht_cache, (cht > 0).astype(np.uint8, copy=False))

        if og_hw is None:
            raise RuntimeError(
                "build_dir_lists returned og_hw=None while return_og_hw=True. "
                f"image_path={img_path}"
            )

        records.append(
            {
                "img_cache": str(img_cache),
                "seg_cache": str(seg_cache),
                "cht_cache": str(cht_cache),
                "path": str(img_path),
                "og_hw": tuple(int(x) for x in og_hw),
            }
        )
    return records

def load_best_weights_if_available(model):
    best_path = model.logdir / "weights_best.h5"
    if best_path.exists():
        print(f"Loading best weights from: {best_path}")
        model.load_weights("weights_best.h5")
    else:
        print("weights_best.h5 not found; keeping current in-memory weights.")
        
def eval_split(
    model,
    img_dir: Union[str, Path],
    output_dir: Union[str, Path],
    rgb_to_grey: str,
    final_hw: Optional[int],
    scale_factor: Optional[float],
    med_cell_area: float,
    ninety_five_perc_area: float,
    epoch,
    partition: str = "test",
    use_cht: bool = True,
    cached_records=None,
    use_tfdata: bool = False,
    val_save_dir: Optional[Union[str, Path]] = None,
    geom_config: Optional[Union[str, Path]] = None,
    preloaded_samples=None,
):
    mdy = strftime("%m%d%Y", gmtime())
    inst_dfs = []
    inst_path = output_dir / f"stardist_validation_{mdy}_inst_metrics.csv"

    if preloaded_samples is not None:
        sample_iter = (
            (img, seg, cht, path, tuple(og_hw))
            for img, seg, cht, path, og_hw in preloaded_samples
        )
    elif cached_records is None:
      sample_iter = build_dir_lists(
            test_dir=img_dir / partition,
            rgb_to_grey=rgb_to_grey,
            final_hw=final_hw,
            scale_factor=scale_factor,
            remove_empty=(partition != "validation"),            
            model_family="stardist",     
            axis="HWC",
            squeeze_img=True,
            lazy=True,
            return_cht_seg=True,
            return_img_paths=True,
            return_og_hw=True,
        )
    else:
        if use_tfdata:
            ds = build_tfdata_from_cached_records(cached_records)
            sample_iter = (
                (img, seg, cht, path.decode("utf-8"), (int(h), int(w)))
                for img, seg, cht, path, h, w in ds.as_numpy_iterator()
            )
        else:
            sample_iter = (
                (
                    np.load(rec["img_cache"]),
                    np.load(rec["seg_cache"]),
                    np.load(rec["cht_cache"]),
                    rec["path"],
                    tuple(rec["og_hw"]),
                )
                for rec in cached_records
            )

    if partition == "test":
        thresholds = [0.25, 0.50, 0.75]
    elif partition == "validation":
        thresholds = np.arange(0.2, 0.95, 0.05).tolist()
        load_best_weights_if_available(model)
    else:
        raise ValueError(f"partition: {partition} must be test or validation")

    for img, seg, cht, path, og_hw in sample_iter:
        img = normalize_stardist_image(img)
        padded_img, crop_slices = pad_image_to_min_edge(img)
        pred_padded, _ = model.predict_instances(
            padded_img,
            n_tiles=model._guess_n_tiles(padded_img),
            show_tile_progress=False,
        )
        pred = pred_padded[crop_slices]
        
        cht_now = cht if use_cht else None

        inst_df_single, _, _ = compare_instance_seg(
            y_pred=pred,
            img=img,
            mask=seg,
            image_path=path,
            cht_binary=cht_now,
            thresholds=thresholds,
            epoch=epoch,
            train_test=partition,
            cellprob_thresholds=None,
            med_cell_area=med_cell_area,
            ninety_five_perc_area=ninety_five_perc_area,
            save_prob_maps=False,
            save_fps_dir=None,
        )
        inst_dfs.append(inst_df_single)
        if partition == "validation":
            save_val_preds(
                preds=[pred],
                img_paths=[path],
                og_hws=[og_hw],
                save_dir=val_save_dir,
                save_overlap=True,
            )
        del pred, inst_df_single
        gc_collect()

    inst_df = pd.concat(inst_dfs, axis=0)
    if partition == "validation":
        inst_df.to_csv(inst_path, index=False)
        annot_agree_recreate(
            patch_dir=val_save_dir,
            geom_config=geom_config,
            partition="validation",
        )

    del inst_dfs
    gc_collect()
    return inst_df

def stardist_epoch_loop(
    img_dir: Union[str, Path],
    model_dir: Union[str, Path],
    output_dir: Union[str, Path],
    rgb_to_grey: str,
    final_hw: Optional[int] = None,
    scale_factor: Optional[float] = None,
    use_cht: bool = True,
    crop_to_cht_bbox: bool = False,
    cht_bbox_halo: int = 5,    
    starting_model_name: str | None = None,
    local_name: str = "stardist_vers_fluo_finetune",
    max_epochs: int = 800,
    epoch_interval: int = 10,
    f_one_nonimprove: int = 50,
    val_save_dir: Optional[Union[str, Path]] = None,
    geom_config: Optional[Union[str, Path]] = None,
    tolerance: float = 1e-12,
    augmenter=None,
    use_gpu: bool = True,
    eager_test_load: bool = False,
):
    preprocess_start = time.perf_counter()

    mdy = strftime("%m%d%Y", gmtime())
    epochs = range(epoch_interval, (max_epochs + 1), epoch_interval)
    model_dir = Path(model_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    img_dir = Path(img_dir).expanduser().resolve()
    test_path = output_dir / f"test_{local_name}_start_{starting_model_name}_{mdy}_ap_metrics.csv"
    max_f1 = float(0)
    temperance = ceil(f_one_nonimprove / epoch_interval)
    non_improve = int(0)
    inst_dfs = []

    if val_save_dir is not None:
        val_save_dir = Path(val_save_dir).expanduser().resolve()
        val_save_dir.mkdir(parents=True, exist_ok=True)

    tracker = TrainingMetricsTracker(
        output_dir=output_dir,
        run_name=f"stardist_{local_name}_{mdy}",
        patch_size=None,
        upscale_factor=scale_factor,
    )

    # Full train split load (non-lazy), taken from train_stardist.py approach.
    tr_data, tr_labels = build_dir_lists(
        test_dir=img_dir / "train",
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        model_family="stardist",        
        axis="HWC",
        squeeze_img=True,
        lazy=False,
        return_cht_seg=False,
        return_img_paths=False,
        return_og_hw=False,
        crop_to_cht_bbox_flag=crop_to_cht_bbox,
        cht_bbox_halo=cht_bbox_halo,        
    )
    tr_pairs = [pad_pair_to_min_edge(normalize_stardist_image(img), seg) for img, seg in zip(tr_data, tr_labels)]
    tr_data = [img for img, _ in tr_pairs]
    tr_labels = [seg for _, seg in tr_pairs]
    
    med_cell_area, ninety_five_perc_area = calc_med_cell_p95(
        mask=tr_labels,
        med_cell_area=None,
        ninety_five_perc_area=None,
    )

    print(f"Train: imgs={len(tr_data)} labels={len(tr_labels)}")
    print(f"use_cht={use_cht}")

    validation_split_dir = img_dir / "validation"
    if validation_split_dir.exists():
        val_fit_data, val_fit_labels = build_dir_lists(
            test_dir=validation_split_dir,
            rgb_to_grey=rgb_to_grey,
            final_hw=final_hw,
            scale_factor=scale_factor,
            remove_empty=False,            
            axis="HWC",
            squeeze_img=True,
            lazy=False,
            return_cht_seg=False,
            return_img_paths=False,
            return_og_hw=False,
            crop_to_cht_bbox_flag=crop_to_cht_bbox,
            cht_bbox_halo=cht_bbox_halo,            
        )
        val_pairs = [pad_pair_to_min_edge(normalize_stardist_image(img), seg) for img, seg in zip(val_fit_data, val_fit_labels)]
        val_fit_data = [img for img, _ in val_pairs]
        val_fit_labels = [seg for _, seg in val_pairs]
        
    if eager_test_load:
        test_data_full, test_labels_full, test_cht_full, test_paths_full, test_og_hws_full = build_dir_lists(
            test_dir=img_dir / "test",
            rgb_to_grey=rgb_to_grey,
            final_hw=final_hw,
            scale_factor=scale_factor,
            model_family="stardist",            
            axis="HWC",
            squeeze_img=True,
            lazy=False,
            return_cht_seg=True,
            return_img_paths=True,
            return_og_hw=True,
            crop_to_cht_bbox_flag=crop_to_cht_bbox,
            cht_bbox_halo=cht_bbox_halo,
        )
        preloaded_test_samples = list(zip(test_data_full, test_labels_full, test_cht_full, test_paths_full, test_og_hws_full))
        test_cache_records = None
    else:
        cache_root = output_dir / "stardist_cache"
        test_cache_records = build_split_cache(
            split_dir=img_dir / "test",
            cache_root=cache_root,
            split="test",
            rgb_to_grey=rgb_to_grey,
            final_hw=final_hw,
            scale_factor=scale_factor,
            crop_to_cht_bbox=crop_to_cht_bbox,
            cht_bbox_halo=cht_bbox_halo,
        )
        preloaded_test_samples = None

    if eager_test_load and len(test_data_full) > 0:
        val_pairs = [pad_pair_to_min_edge(normalize_stardist_image(img), seg) for img, seg in zip(test_data_full, test_labels_full)]
        val_fit_data = [img for img, _ in val_pairs]
        val_fit_labels = [seg for _, seg in val_pairs]
        val_fit_tuple = (val_fit_data, val_fit_labels)
    elif len(test_cache_records) > 0:
        val_pairs = [
            pad_pair_to_min_edge(normalize_stardist_image(np.load(rec["img_cache"])), np.load(rec["seg_cache"]))
            for rec in test_cache_records
        ]
        val_fit_data = [img for img, _ in val_pairs]
        val_fit_labels = [seg for _, seg in val_pairs]
        val_fit_tuple = (val_fit_data, val_fit_labels)
        
    if val_fit_tuple is None:
        raise ValueError(
            "Validation data is required but no samples were found in "
            f" {img_dir / 'test'}"
            "Ensure split contains paired images and labels."
        )

    preprocess_seconds = time.perf_counter() - preprocess_start

    for ep in epochs:
        tracker.start_epoch(ep, epoch_span=epoch_interval)

        if ep == epoch_interval:
            if starting_model_name is None:
                n_rays = [2 ** i for i in range(2, 7)]
                scores = []
                ran_rays = []
                for r in tqdm(n_rays):
                    ray_sample = tr_labels[: min(len(tr_labels), 64)]
                    recon_tr_labels = [relabel_image_stardist(lbl, n_rays=r) for lbl in ray_sample]
                    mean_iou = matching_dataset(ray_sample, recon_tr_labels, thresh=0, show_progress=False).mean_true_score
                    scores.append(mean_iou)
                    ran_rays.append(r)
                    if mean_iou >= 0.9:
                        break
                print(f"Chosen # of rays is {ran_rays[-1]} which has an mIOU = {scores[-1]}")

                grid = (2, 2)
                example = tr_data[0]
                n_channel = 1 if example.ndim == 2 else example.shape[-1]
                conf = Config2D(
                    n_rays=ran_rays[-1],
                    grid=grid,
                    use_gpu=use_gpu,
                    n_channel_in=n_channel,
                )
                model = StarDist2D(conf, name=local_name, basedir=str(model_dir))
                median_size = calculate_extents(tr_labels[: min(len(tr_labels), 64)], np.median)
                fov = np.array(model._axes_tile_overlap('YX'))
                print(f"median object size:      {median_size}")
                print(f"network field of view :  {fov}")
                if any(median_size > fov):
                    print("WARNING: median object size larger than field of view of the neural network.")
            else:
                base_model = StarDist2D.from_pretrained(starting_model_name)
                conf = base_model.config
                model = StarDist2D(conf, name=local_name, basedir=str(model_dir))
                model.keras_model.set_weights(base_model.keras_model.get_weights())
        else:
            model = StarDist2D(None, name=local_name, basedir=str(model_dir))

        train_step_start = time.perf_counter()
        model.train(
            tr_data,
            tr_labels,
            validation_data=val_fit_tuple,
            augmenter=augmenter,
            epochs=epoch_interval,
        )
        tracker.record_step(step_start=train_step_start, samples_in_batch=max(len(tr_data), 1))

        if len(tr_data) > 50:
            indices = sample(range(len(tr_data)), 50)
            sub_tr_data = [tr_data[i] for i in indices]
            sub_tr_labels = [tr_labels[i] for i in indices]
            model.optimize_thresholds(sub_tr_data, sub_tr_labels)
        else:
            model.optimize_thresholds(tr_data, tr_labels)

        inst_df = eval_split(
            model=model,
            img_dir=img_dir,
            output_dir=output_dir,
            rgb_to_grey=rgb_to_grey,
            final_hw=final_hw,
            scale_factor=scale_factor,
            partition="test",
            use_cht=use_cht,
            cached_records=test_cache_records,
            use_tfdata=(not eager_test_load),
            med_cell_area=med_cell_area,
            ninety_five_perc_area=ninety_five_perc_area,
            epoch=ep,
            val_save_dir=None,
            geom_config=None,
            preloaded_samples=preloaded_test_samples,
        )
        gc_collect()
        inst_dfs.append(inst_df)

        tot_tp = inst_df["tp"].sum()
        tot_fp = inst_df["fp"].sum()
        tot_fn = inst_df["fn"].sum()
        tot_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0
        tot_recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0
        tot_f1 = (2 * tot_prec * tot_recall) / (tot_prec + tot_recall) if (tot_prec + tot_recall) > 0 else 0
        tracker.end_epoch()
        print(f"Epoch {ep}: Test Images - AP = {tot_prec:.3f}, Recall = {tot_recall:.3f}, F1 = {tot_f1:.3f}")

        improved = tot_f1 > (max_f1 + tolerance)
        if improved:
            non_improve = 0
            max_f1 = tot_f1
            tracker.maybe_mark_best(monitored_metric_value=float(tot_f1), maximize=True)
            print("F1 improved; relying on StarDist-managed weights_best.h5 for best-checkpoint loading.")
        else:
            non_improve += 1
            print(
                f"No improvement for {non_improve}/{temperance} checks "
                f"(best F1={max_f1:.3f}, current F1={tot_f1:.3f}, tol={tolerance})."
            )

            if non_improve >= temperance:
                test_df = pd.concat(inst_dfs, axis=0)
                print(
                    f"Early stopping at epoch {ep} "
                    f"(best F1={max_f1:.3f}; last F1={tot_f1:.3f}) "
                    f"(no improvement for {temperance} checks)."
                )

                val_df = eval_split(
                    model=model,
                    img_dir=img_dir,
                    output_dir=output_dir,
                    rgb_to_grey=rgb_to_grey,
                    final_hw=final_hw,
                    scale_factor=scale_factor,
                    partition="validation",
                    use_cht=use_cht,
                    cached_records=None,
                    use_tfdata=False,
                    med_cell_area=med_cell_area,
                    ninety_five_perc_area=ninety_five_perc_area,
                    epoch=ep,
                    val_save_dir=val_save_dir,
                    geom_config=geom_config,
                )
                test_df.to_csv(test_path)
                del val_df
                gc_collect()

                tracker.finalize(
                    preprocess_seconds=preprocess_seconds,
                    disk_bytes=directory_size_bytes(model_dir),
                    batch_size=None,
                    trainable_params=int(model.keras_model.count_params()),
                    stop_reason="f1_early_stopping",
                )

                return model, pd.concat(inst_dfs, axis=0), med_cell_area, ninety_five_perc_area

    test_df = pd.concat(inst_dfs, axis=0)
    print(f"Full training to epoch {ep} Test :(F1 = {tot_f1})")

    load_best_weights_if_available(model)

    if len(tr_data) > 50:
        indices = sample(range(len(tr_data)), 50)
        sub_tr_data = [tr_data[i] for i in indices]
        sub_tr_labels = [tr_labels[i] for i in indices]
        model.optimize_thresholds(sub_tr_data, sub_tr_labels)
    else:
        model.optimize_thresholds(tr_data, tr_labels)

    val_df = eval_split(
        model=model,
        img_dir=img_dir,
        output_dir=output_dir,
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        partition="validation",
        use_cht=use_cht,
        cached_records=None,
        use_tfdata=False,
        med_cell_area=med_cell_area,
        ninety_five_perc_area=ninety_five_perc_area,
        epoch=ep,
        val_save_dir=val_save_dir,
        geom_config=geom_config,
    )
    test_df.to_csv(test_path)
    del val_df
    gc_collect()

    tracker.finalize(
        preprocess_seconds=preprocess_seconds,
        disk_bytes=directory_size_bytes(model_dir),
        batch_size=None,
        trainable_params=int(model.keras_model.count_params()),
        stop_reason="max_epochs",
    )
    return model, test_df, med_cell_area, ninety_five_perc_area

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Hybrid StarDist trainer (full train load + cached test eval).')
    parser.add_argument('--img_dir', metavar='image_directory', type=str, default=str(Path.cwd()))
    parser.add_argument('--model_dir', metavar='mdir', type=str, default=str(Path.cwd() / "models"))
    parser.add_argument('--output_dir', metavar='odir', type=str, default=str(Path.cwd() / "output"))
    parser.add_argument('--local_name', metavar='given_str', type=str, default="stardist_vers_fluo_finetune")
    parser.add_argument('--starting_stardist_model', metavar='start_mod', type=str, default="2D_versatile_fluo")
    parser.add_argument(
        '--rgb_to_grey',
        choices=['rgb', 'none', 'stdgreyconv', 'auto', 'pick_red', 'pick_green', 'pick_blue'],
        default='pick_red',
    )
    parser.add_argument('--final_hw', metavar='ph', type=int, default=None)
    parser.add_argument('--scale_factor', type=float, default=None)
    parser.add_argument('--goal_diameter', type=float, default=None)
    parser.add_argument('--f_one_nonimprove', metavar='non_improving_epochs_allowed', type=int, default=50)
    parser.add_argument('--max_epochs', type=int, default=500)
    parser.add_argument('--epoch_interval', type=int, default=10)
    parser.add_argument('--augmenter', type=bool, default=True)
    parser.add_argument('--quick_demo', type=bool, default=False)
    parser.add_argument('--total_memory', type=int, default=48000)
    parser.add_argument("--no_cht", action="store_true")
    parser.add_argument(
        "--crop_to_cht_bbox",
        action="store_true",
        help="Crop raw + labels to the CHT mask bounding box before resize transforms.",
    )
    parser.add_argument(
        "--cht_bbox_halo",
        type=int,
        default=5,
        help="Halo (pixels) added on each side of the CHT bounding box crop.",
    )    
    parser.add_argument('--val_save_dir', metavar='image_directory', type=str, default=None)
    parser.add_argument('--geom_config', metavar='config', type=str, default=None)
    parser.add_argument(
        "--eager_test_load",
        action="store_true",
        help="Preload test split into memory once (non-lazy) instead of cached lazy/tf.data iteration.",
    )    
    return parser


def cli(args: argparse.Namespace):
    output_dir = Path(args.output_dir).expanduser().resolve()
    model_dir = Path(args.model_dir).expanduser().resolve()
    img_dir = Path(args.img_dir).expanduser().resolve()

    use_cht = not args.no_cht

    assert img_dir.exists(), f"[ERROR] {img_dir} does not exist."
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.final_hw is None and args.scale_factor is None and isinstance(args.goal_diameter, float):
        scale_factor, mca, p95 = find_diameter_aware_scale_factor(
            input_dir=img_dir / "train",
            goal_diameter=args.goal_diameter,
        )
    else:
        scale_factor = args.scale_factor
        mca = 9
        p95 = 18
        
    use_gpu = True and gputools_available()

    if use_gpu:
        from csbdeep.utils.tf import limit_gpu_memory
        limit_gpu_memory(0.8, total_memory=args.total_memory)

    def random_fliprot(img, mask):
        assert img.ndim >= mask.ndim
        axes = tuple(range(mask.ndim))
        perm = tuple(np.random.permutation(axes))
        img = img.transpose(perm + tuple(range(mask.ndim, img.ndim)))
        mask = mask.transpose(perm)
        for ax in axes:
            if np.random.rand() > 0.5:
                img = np.flip(img, axis=ax)
                mask = np.flip(mask, axis=ax)
        return img, mask

    def random_intensity_change(img):
        return img * np.random.uniform(0.6, 2) + np.random.uniform(-0.2, 0.2)

    if args.augmenter:
        def augmenter(x, y):
            x, y = random_fliprot(x, y)
            x = random_intensity_change(x)
            sig = 0.02 * np.random.uniform(0, 1)
            x = x + sig * np.random.normal(0, 1, x.shape)
            return x, y
    else:
        augmenter = None

    if args.quick_demo:
        print("Quick demo mode is not implemented in hybrid script.")
        return 0

    mdy = strftime("%m%d%Y", gmtime())
    derived = {
        "img_dir_resolved": str(img_dir),
        "model_dir_resolved": str(model_dir),
        "output_dir_resolved": str(output_dir),
        "local_name": args.local_name,
        "starting_stardist_model": args.starting_stardist_model,
        "use_gpu": use_gpu,
        "use_cht": bool(use_cht),
        "rgb_to_grey": args.rgb_to_grey,
        "goal_diameter": args.goal_diameter,
        "final_hw": args.final_hw,
        "scale_factor": scale_factor,
        "crop_to_cht_bbox": bool(args.crop_to_cht_bbox),
        "cht_bbox_halo": int(args.cht_bbox_halo),        
        "run_date": mdy,
    }

    _, _, mca, p95 = stardist_epoch_loop(
        starting_model_name=args.starting_stardist_model,
        local_name=args.local_name,
        img_dir=img_dir,
        model_dir=model_dir,
        output_dir=output_dir,
        rgb_to_grey=args.rgb_to_grey,
        final_hw=args.final_hw,
        scale_factor=scale_factor,
        use_cht=use_cht,
        crop_to_cht_bbox=args.crop_to_cht_bbox,
        cht_bbox_halo=args.cht_bbox_halo,        
        max_epochs=args.max_epochs,
        epoch_interval=args.epoch_interval,
        f_one_nonimprove=args.f_one_nonimprove,
        val_save_dir=args.val_save_dir,
        geom_config=args.geom_config,
        tolerance=float(1e-12),
        augmenter=augmenter,
        use_gpu=use_gpu,
        eager_test_load=args.eager_test_load,
    )

    manifests = {}
    derived["med_cell_area"] = float(mca) if mca is not None else None
    derived["ninety_five_perc_area"] = float(p95) if p95 is not None else None
    save_run_bundle(out_dir=output_dir, args=args, derived=derived, manifests=manifests)

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
