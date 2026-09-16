## scatch for stardist training -- uses tensorflow and conda-env stardist_env
from __future__ import print_function, unicode_literals, absolute_import, division
import sys
import os
import gc
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from glob import glob
from tqdm import tqdm
import pandas as pd
from csbdeep.utils import normalize
from math import ceil
from time import gmtime, strftime
import time
from random import sample
from pathlib import Path
from datetime import datetime
from shutil import copy2
from typing import Optional, Union, List, Tuple

from stardist import fill_label_holes, random_label_cmap, relabel_image_stardist, calculate_extents, gputools_available
from stardist.matching import matching, matching_dataset
from stardist.models import Config2D, StarDist2D, StarDistData2D

import argparse

## to get correct patches
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.utils.measure_compute import (
  TrainingMetricsTracker,
  count_trainable_parameters,
  directory_size_bytes,
)

current_dir = os.path.dirname(__file__)
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)
from benchmark_comp.benchmark_utils import (
  RawResizeTransform,
  LabelResizeTransform,
  img_rgb_to_tensor,
  build_dir_lists,
  relabel_seg,
  make_manifest,
  save_run_bundle,
  find_diameter_aware_scale_factor,
  save_val_preds,
  annot_agree_recreate
)

def gc_collect():
    gc.collect()

def build_tfdata_from_cached_records(cached_records,
                                     cache_file: Optional[Union[str, Path]] = None,
                                     prefetch: bool = True):
    if tf is None:
        raise RuntimeError("TensorFlow is required for tf.data pipeline but is not available.")

    img_paths = [rec["img_cache"] for rec in cached_records]
    seg_paths = [rec["seg_cache"] for rec in cached_records]
    cht_paths = [rec["cht_cache"] for rec in cached_records]
    src_paths = [rec["path"] for rec in cached_records]
    og_h = [int(rec["og_hw"][0]) for rec in cached_records]
    og_w = [int(rec["og_hw"][1]) for rec in cached_records]

    ds = tf.data.Dataset.from_tensor_slices((img_paths, seg_paths, cht_paths, src_paths, og_h, og_w))

    def _load_numpy(img_p, seg_p, cht_p, src_p, h, w):
        def _np_loader(ip, sp, cp, sr, hh, ww):
            img = np.load(ip.decode("utf-8"), mmap_mode="r").astype(np.float32, copy=False)
            seg = np.load(sp.decode("utf-8"), mmap_mode="r").astype(np.int32, copy=False)
            cht = np.load(cp.decode("utf-8"), mmap_mode="r").astype(np.uint8, copy=False)
            src = sr.decode("utf-8")
            return img, seg, cht, src, np.int32(hh), np.int32(ww)

        img, seg, cht, src, hh, ww = tf.numpy_function(
            _np_loader, [img_p, seg_p, cht_p, src_p, h, w],
            Tout=[tf.float32, tf.int32, tf.uint8, tf.string, tf.int32, tf.int32]
        )
        src.set_shape([])
        hh.set_shape([])
        ww.set_shape([])
        return img, seg, cht, src, hh, ww

    ds = ds.map(_load_numpy, num_parallel_calls=tf.data.AUTOTUNE)
    if cache_file:
        ds = ds.cache(str(cache_file))
    else:
        ds = ds.cache()
    if prefetch:
        ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

def build_split_cache(split_dir: Path,
                      cache_root: Path,
                      split: str,
                      rgb_to_grey: str,
                      final_hw: Optional[int],
                      scale_factor: Optional[float]):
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
        axis="HWC",
        squeeze_img=True,
        lazy=True,
    )

    for idx, (img, seg, cht, img_path, og_hw) in enumerate(sample_iter):
        if idx % 25 == 0:
            print(f"[CACHE] {split}: processed {idx} samples", flush=True)

        img_cache = cache_dir / f"{idx:06d}_img.npy"
        seg_cache = cache_dir / f"{idx:06d}_seg.npy"
        cht_cache = cache_dir / f"{idx:06d}_cht.npy"

        if not img_cache.exists():
            # float16 cuts cache footprint ~2x versus float32 while preserving normalized intensity range.
            np.save(img_cache, normalize(img, 1, 99.8, axis=(0, 1)).astype(np.float16, copy=False))
        if not seg_cache.exists():
            seg_rel = relabel_seg([seg])[0]
            seg_max = int(seg_rel.max()) if seg_rel.size > 0 else 0
            if seg_max <= 255:
                seg_dtype = np.uint8
            elif seg_max <= 65535:
                seg_dtype = np.uint16
            else:
                seg_dtype = np.int32
            np.save(seg_cache, seg_rel.astype(seg_dtype, copy=False))
        if not cht_cache.exists():
            np.save(cht_cache, (cht > 0).astype(np.uint8, copy=False))

        records.append({
            "img_cache": str(img_cache),
            "seg_cache": str(seg_cache),
            "cht_cache": str(cht_cache),
            "path": str(img_path),
            "og_hw": tuple(int(x) for x in og_hw),
        })

    return records

def _find_raw_for_stem(split_dir: Path, stem: str) -> Path:
    candidates = []
    for ext in (".tif", ".tiff", ".TIF", ".TIFF", ".png", ".PNG", ".jpg", ".jpeg"):
        p = split_dir / f"{stem}{ext}"
        if p.exists():
            candidates.append(p)
    if not candidates:
        raise FileNotFoundError(f"Could not find raw image for stem '{stem}' in {split_dir}")
    return candidates[0]


def _collect_split_pairs(split_dir: Path) -> List[Tuple[Path, Path]]:
    seg_paths = sorted(split_dir.glob("*_seg.npy"))
    pairs: List[Tuple[Path, Path]] = []
    for seg_path in seg_paths:
        stem = seg_path.name[:-len("_seg.npy")]
        raw_path = _find_raw_for_stem(split_dir, stem)
        pairs.append((raw_path, seg_path))
    if not pairs:
        raise RuntimeError(f"No *_seg.npy labels found in {split_dir}")
    return pairs


class LazyImageList:
    def __init__(self, pairs: List[Tuple[Path, Path]], raw_transform: RawResizeTransform):
        self.pairs = pairs
        self.raw_transform = raw_transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        raw_path, _ = self.pairs[idx]
        chw_t = img_rgb_to_tensor(raw_path, device=None, normalize01=False)
        img = self.raw_transform(chw_t)
        img = np.transpose(img, (1, 2, 0))
        if img.ndim == 3 and img.shape[-1] == 1:
            img = img[..., 0]
        return normalize(img, 1, 99.8, axis=(0, 1))


class LazyLabelList:
    def __init__(self, pairs: List[Tuple[Path, Path]], label_transform: LabelResizeTransform):
        self.pairs = pairs
        self.label_transform = label_transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        _, seg_path = self.pairs[idx]
        seg = np.load(seg_path, allow_pickle=True)
        if isinstance(seg, np.ndarray) and seg.dtype == object:
            seg = seg.item()
            if isinstance(seg, dict) and "masks" in seg:
                seg = seg["masks"]
        seg = np.asarray(seg)
        seg = self.label_transform(seg)
        seg = relabel_seg([seg])[0]
        return seg

class CachedImageList:
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        return np.load(self.records[idx]["img_cache"], mmap_mode="r")


class CachedLabelList:
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        return np.load(self.records[idx]["seg_cache"], mmap_mode="r")
      
def load_best_weights_if_available(model):
    best_weights = model.logdir / "weights_best_f1.h5"
    if best_weights.exists():
        model.keras_model.load_weights(str(best_weights))
        print(f"Loaded best F1 checkpoint for validation: {best_weights}")
    else:
        print("Best F1 checkpoint not found; using current model weights for validation.")

def eval_split(model,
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
               ):
                 
    mdy = strftime("%m%d%Y", gmtime())                 
    inst_dfs = []
    inst_path = output_dir / f"stardist_validation_{mdy}_inst_metrics.csv"

    if cached_records is None:
        sample_iter = build_dir_lists(
            test_dir=img_dir / partition,
            rgb_to_grey=rgb_to_grey,
            final_hw=final_hw,
            scale_factor=scale_factor,
            axis="HWC",
            squeeze_img=True,
            lazy=True,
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
                    np.load(rec["img_cache"], mmap_mode="r"),
                    np.load(rec["seg_cache"], mmap_mode="r"),
                    np.load(rec["cht_cache"], mmap_mode="r"),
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
        raise ValueError(f"partition: {partition} must be train or test")

    for img, seg, cht, path, og_hw in sample_iter:
        
        img = normalize(img, 1, 99.8, axis=(0,1))
        pred = model.predict_instances(img, n_tiles=model._guess_n_tiles(img), show_tile_progress=False)[0]

        ## if False, then do not use -- turned to None
        cht_now  = cht if use_cht else None    

        inst_df_single, _, _ = compare_instance_seg(
            y_pred=pred,
            img=img,
            mask=seg,
            image_path=path,
            cht_binary=cht_now,
            thresholds=thresholds,
            epoch=epoch,
            train_test="test",
            cellprob_thresholds=None,
            med_cell_area=med_cell_area,
            ninety_five_perc_area=ninety_five_perc_area,
            save_prob_maps=False,
            save_fps_dir=None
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

def stardist_epoch_loop(img_dir: Union[str, Path],
                        model_dir: Union[str, Path],
                        output_dir: Union[str, Path],
                        rgb_to_grey: str,
                        final_hw: Optional[int] = None,
                        scale_factor: Optional[float] = None,
                        use_cht: bool = True,
                        starting_model_name: str | None = None,
                        local_name: str = "stardist_vers_fluo_finetune",
                        max_epochs: int = 800,
                        epoch_interval: int = 10,
                        f_one_nonimprove: int = 50,
                        val_save_dir: Optional[Union[str, Path]] = None,
                        geom_config: Optional[Union[str, Path]] = None,
                        tolerance: float = 0.01,
                        augmenter=None,
                        use_gpu: bool = True,
                        ):
    """
    args:
      img_dir (str): image directory w/ train/, test/, validation/ split
      starting_model_name (str): name of stardist starting model (default: 2D_versatile_fluo)
      local_name (str): model name in chosen model_dir
      model_dir (str): chosen directory to save stardist model
      output_dir (str): output directory to save model's instance seg analysis
      max_epochs (int): highest number of allowed epochs
      epoch_interval (int): # of epochs between instance segmentation testing
      f_one_nonimprove (int): # of epochs before stopping due to no improvement in F1 score
      tolerance (float): difference between previous F1 score to be considered improvement
      augmenter: stardist augmenter function or None
      use_gpu (bool): var if gpu with gpu_tools available for training/inference
    returns:
      model: returns stardist model so do not have to reload for validation images
      comb_df (pd array): instance segmentation dataframe
    """
    preprocess_start = time.perf_counter()

    ## need date
    mdy = strftime("%m%d%Y", gmtime())
    epochs = range(epoch_interval, (max_epochs + 1), epoch_interval)
    model_dir = Path(model_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    img_dir = Path(img_dir).expanduser().resolve()
    test_path = output_dir / f"test_{local_name}_start_{starting_model_name}_{mdy}_ap_metrics.csv"
    val_path = output_dir / f"val_{local_name}_start_{starting_model_name}_{mdy}_ap_metrics.csv"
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

    cache_root = output_dir / "stardist_cache"
    train_cache_records = build_split_cache(
        split_dir=img_dir / "train",
        cache_root=cache_root,
        split="train",
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
    )
    
    test_cache_records = build_split_cache(
        split_dir=img_dir / "test",
        cache_root=cache_root,
        split="test",
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor
        )
    tr_roots = [rec["path"] for rec in train_cache_records]
    tr_data = CachedImageList(train_cache_records)
    tr_labels = CachedLabelList(train_cache_records)
    
    print(f"Train: imgs={len(tr_data)} labels={len(tr_labels)} paths={len(tr_roots)}")
    print(f"use_cht={use_cht}")

    stats_labels = [tr_labels[i] for i in range(min(len(tr_labels), 256))]
    med_cell_area, ninety_five_perc_area = calc_med_cell_p95(
        mask=stats_labels,
        med_cell_area=None,
        ninety_five_perc_area=None
    )
    del stats_labels
    
    gc_collect()
    if len(test_cache_records) > 0:
        val_fit_data = CachedImageList(test_cache_records)
        val_fit_labels = CachedLabelList(test_cache_records)
    else:
        val_fit_data = tr_data
        val_fit_labels = tr_labels
    val_fit_tuple = (val_fit_data, val_fit_labels)
    
    preprocess_seconds = time.perf_counter() - preprocess_start

    for ep in epochs:
        tracker.start_epoch(ep, epoch_span=epoch_interval)

        if ep == epoch_interval:
            if starting_model_name is None:
                n_rays = [2 ** i for i in range(2, 7)]
                scores = []
                ran_rays = []
                for r in tqdm(n_rays):
                    ray_sample = [tr_labels[i] for i in range(min(len(tr_labels), 64))]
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
                median_size = calculate_extents([tr_labels[i] for i in range(min(len(tr_labels), 64))], np.median)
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
            epochs=epoch_interval
        )
        tracker.record_step(step_start=train_step_start, samples_in_batch=max(len(tr_data), 1))

        if len(tr_data) > 50:
            indices = sample(range(len(tr_data)), 50)
            sub_tr_data = [tr_data[i] for i in indices]
            sub_tr_labels = [tr_labels[i] for i in indices]
            model.optimize_thresholds(sub_tr_data, sub_tr_labels)
        else:
            model.optimize_thresholds(tr_data, tr_labels)

        inst_df = eval_split(model=model,
                             img_dir=img_dir,
                             output_dir=output_dir,
                             rgb_to_grey=rgb_to_grey,
                             final_hw=final_hw,
                             scale_factor=scale_factor,
                             partition="test",
                             use_cht=use_cht,
                             cached_records=test_cache_records,
                             use_tfdata=True,
                             med_cell_area=med_cell_area,
                             ninety_five_perc_area=ninety_five_perc_area,
                             epoch=ep,
                             val_save_dir=None,
                             geom_config=None,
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

            latest_weights = model.logdir / "weights_now.h5"
            best_weights = model.logdir / "weights_best_f1.h5"
            if latest_weights.exists():
                copy2(latest_weights, best_weights)
                print(f"Saved new best F1 checkpoint: {best_weights}")
        else:
            non_improve += 1
            print(f"No improvement for {non_improve}/{temperance} checks "
                  f"(best F1={max_f1:.3f}, current F1={tot_f1:.3f}, tol={tolerance}).")

            if non_improve >= temperance:
                test_df = pd.concat(inst_dfs, axis=0)
                print(f"Early stopping at epoch {ep} "
                      f"(best F1={max_f1:.3f}; last F1={tot_f1:.3f}) "
                      f"(no improvement for {temperance} checks).")

                val_df = eval_split(model=model,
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

    val_df = eval_split(model=model,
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
    parser = argparse.ArgumentParser(description='Finetune a pre-trained model for HSPC segmentation using Stardist')
    parser.add_argument('--img_dir', metavar='image_directory', type=str, default=str(Path.cwd()),
                        help='Image directory: All images in this directory will be evaluated')
    parser.add_argument('--model_dir', metavar='mdir', type=str, default=str(Path.cwd() / "models"),
                        help='''Model directory: where checkpoints will be saved''')
    parser.add_argument('--output_dir', metavar='odir', type=str, default=str(Path.cwd() / "output"),
                        help='Output directory: Where metrics .csv will be saved')
    parser.add_argument('--local_name', metavar='given_str', type=str, default="stardist_vers_fluo_finetune",
                        help="model name used in .ph file")
    parser.add_argument('--starting_stardist_model', metavar='start_mod', type=str, default="2D_versatile_fluo",
                        help="starting_model_name (str): name of stardist starting model (default: 2D_versatile_fluo)")
    parser.add_argument(
        '--rgb_to_grey',
        choices=['rgb', 'none', 'stdgreyconv', 'auto', 'pick_red', 'pick_green', 'pick_blue'],
        default='pick_red',
        help='Color handling: rgb=3ch; stdgreyconv=fixed 0.299/0.587/0.114; default = pick_red -- just run on first channel.'
    )
    parser.add_argument('--final_hw', metavar='ph', type=int, default=None,
                    help='Patch size provided to stardist (resized to these dims) Default = None, but should run 256 HW:(256,256)')
    parser.add_argument('--scale_factor', type=float, default=None)
    parser.add_argument(
        "--goal_diameter",
        type=float,
        default=None,
        help=(
            "Target cell diameter in pixels used to compute an image scale factor. "
            "The script estimates the median cell diameter from segmentation masks "
            "and rescales images so that the median cell diameter matches this value. "
            "Default: None."
        ),
    )
    parser.add_argument('--f_one_nonimprove', metavar='non_improving_epochs_allowed', type=int, default=50,
                        help='Number of epochs that training loop will run with no improvement in test image loss value')
    parser.add_argument('--max_epochs', type=int, default=500,
                        help='max # of epochs allowed in training')
    parser.add_argument('--epoch_interval', type=int, default=10,
                        help='# of epochs between instance segmentation metrics analysis')
    parser.add_argument('--augmenter', type=bool, default=True,
                        help='True if allowing for augmentation of training data - default = True')
    parser.add_argument('--quick_demo', type=bool, default=False,
                        help='True if want to just run quick demo - default = False')
    parser.add_argument('--pretrained', type=bool, default=True,
                        help='True if want to run on pretrained model - default = True')
    parser.add_argument('--total_memory', type=int, default=48000,
                        help='Total GPU in MiB for training loop')
    parser.add_argument(
        "--no_cht",
        action="store_true",
        help="Disable use of CHT binary masks (default is to use CHT)."
    )
    parser.add_argument('--val_save_dir', metavar='image_directory', type=str, default=None,
                        help="""Validation Prediction Dir: All validation images in
                              dir will have .png, _mask.png, _inst.npy, and _seg.npy""")
    parser.add_argument('--geom_config', metavar='config', type=str, default=None,
                        help="""Where CHT and patchwise dims to create full-size stitched""")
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
        scale_factor = find_diameter_aware_scale_factor(
            input_dir=img_dir / "train",
            goal_diameter=args.goal_diameter,
        )
    else:
        scale_factor = args.scale_factor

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
        img = img * np.random.uniform(0.6, 2) + np.random.uniform(-0.2, 0.2)
        return img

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
        print(
            "NOTE: This is only for a quick demonstration!\n"
            "      Please set the variable 'quick_demo = False' for proper (long) training.",
            file=sys.stderr, flush=True
        )

        tr_data, tr_labels, tr_mask_data, tr_roots, tr_og_hws = build_dir_lists(
            test_dir=img_dir / "train",
            rgb_to_grey=args.rgb_to_grey,
            final_hw=args.final_hw,
            scale_factor=scale_factor,
            axis="HWC",
            squeeze_img=True
        )
        
        model = StarDist2D.from_pretrained(args.starting_stardist_model)
        model.train(
            tr_data,
            tr_labels,
            validation_data=None,
            augmenter=augmenter,
            epochs=2,
            steps_per_epoch=10
        )

        print("====> Stopping training and loading previously trained demo model from disk.", file=sys.stderr, flush=True)
        model = StarDist2D.from_pretrained('2D_demo')
        return 0
    else:
        print("Training own model")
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
        }

        model, comb_df, mca, p95 = stardist_epoch_loop(
            starting_model_name=args.starting_stardist_model,
            local_name=args.local_name,
            img_dir=img_dir,
            model_dir=model_dir,
            output_dir=output_dir,
            rgb_to_grey=args.rgb_to_grey,
            final_hw=args.final_hw,
            scale_factor=scale_factor,
            use_cht=use_cht,
            max_epochs=args.max_epochs,
            epoch_interval=args.epoch_interval,
            f_one_nonimprove=args.f_one_nonimprove,
            val_save_dir=args.val_save_dir,
            geom_config=args.geom_config,
            tolerance=float(0.001),
            augmenter=augmenter,
            use_gpu=use_gpu,
        )
        
        manifests = {} ## help me recreate these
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
