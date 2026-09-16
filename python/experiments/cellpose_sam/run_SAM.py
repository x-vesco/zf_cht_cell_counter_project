import os
import sys
import random
import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm
from itertools import islice
from cellpose import models

random.seed(43210)

# prepend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)

# experiments dir
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)

from benchmark_comp.benchmark_utils import (
    resize_instance_mask_to_hw,
    create_inference_lists,
    load_run_bundle,
    start_inference_record,
    joint_measure_compute,    
)

def _batched(seq, size: int):
    """Yield fixed-size lists from ``seq`` without changing item order."""

    size = max(1, int(size))
    iterator = iter(seq)
    while True:
        batch = list(islice(iterator, size))
        if not batch:
            break
        yield batch


def _resolve_outer_image_batch_size(*, eval_batch_size: int, inference_mode: str | None, outer_image_batch_size: int | None) -> int | None:
    """Resolve Cellpose-SAM outer image batching; None means all images."""

    if outer_image_batch_size is not None:
        return max(1, int(outer_image_batch_size))

    env_outer = os.environ.get("CELLPOSE_SAM_OUTER_IMAGE_BATCH_SIZE")
    if env_outer:
        return max(1, int(env_outer))

    mode = (inference_mode or os.environ.get("CELLPOSE_SAM_INFERENCE_MODE") or "all_images").strip().lower()
    if mode in {"all", "all_images", "all-images", "full", "full_batch"}:
        return None
    if mode in {"single", "single_image", "per_image", "per-image"}:
        return 1
    if mode in {"batched", "batch", "outer_batch", "outer-batch"}:
        return max(1, int(eval_batch_size))
    raise ValueError(
        "CELLPOSE_SAM_INFERENCE_MODE/inference_mode must be one of "
        "all_images, single_image, or batched, or set CELLPOSE_SAM_OUTER_IMAGE_BATCH_SIZE."
    )


def run_SAM(*, run_json: Path, input_dir: Path, batch_size: int = 8, inference_mode: str | None = None, outer_image_batch_size: int | None = None):
    effective_batch_size = max(1, int(batch_size))
    effective_outer_image_batch_size = _resolve_outer_image_batch_size(
        eval_batch_size=effective_batch_size,
        inference_mode=inference_mode,
        outer_image_batch_size=outer_image_batch_size,
    )
    record = start_inference_record(
          model_name="cellpose_sam",
          run_json=run_json,
          input_dir=input_dir,
          extra_config={
              "batch_size": int(batch_size),
              "cellpose_eval_batch_size": effective_batch_size,
              "outer_image_batch_size": "all_images" if effective_outer_image_batch_size is None else effective_outer_image_batch_size,
          },
          )
    bundle = load_run_bundle(run_json)

    args = bundle["args"]
    derived = bundle.get("derived", {})

    # Reconstruct settings used during training
    model_type = derived.get("model_type", args.get("model_type", "vit_b_lm"))
    rgb_to_grey = derived.get("rgb_to_grey", args.get("rgb_to_grey", "pick_red"))
    final_hw = derived.get("final_hw", args.get("final_hw", None))
    scale_factor = derived.get("scale_factor", args.get("scale_factor", None))
    flow_threshold = derived.get("flow_threshold", args.get("flow_threshold", None))
    cellprob_threshold = derived.get("cellprob_threshold", args.get("cellprob_threshold", None))
    min_size = derived.get("min_size", 9)
    sub_dir_name = derived.get("sub_dir_name", "cpsam_030526_lr5e-05_ft1.0_ct-1.0")
    
    model_dir_str = derived.get("model_dir_resolved", args.get("model_dir", "."))
    model_dir = Path(model_dir_str).expanduser().resolve()

    pretrained_model = model_dir / sub_dir_name / "models" /  "best.ph"
    assert pretrained_model.exists(), f"{pretrained_model} pretrained model file not found"

    model = models.CellposeModel(gpu=True, pretrained_model=str(pretrained_model))

    imgs, img_paths, orig_hw = create_inference_lists(
        inf_dir=input_dir,
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        model_family="cellpose_sam",        
        axis="HWC",
        squeeze_img=True,
    )

    if len(img_paths) == 0:
        raise RuntimeError(f"No images found in {input_dir}")
      
    indexed_inputs = list(zip(imgs, img_paths, orig_hw))
    if effective_outer_image_batch_size is None:
        effective_outer_image_batch_size = len(indexed_inputs)
        record["config"]["outer_image_batch_size"] = effective_outer_image_batch_size
        record["config"]["outer_image_batch_mode"] = "all_images"
    else:
        record["config"]["outer_image_batch_mode"] = "fixed"
    print(
        f"[INFO] Cellpose-SAM running {len(img_paths)} image(s) with "
        f"outer_image_batch_size={effective_outer_image_batch_size}; "
        f"Cellpose eval/patch batch_size={effective_batch_size}."
        )
    out_paths = []
    for chunk in tqdm(
        _batched(indexed_inputs, effective_outer_image_batch_size),
        total=(len(indexed_inputs) + effective_outer_image_batch_size - 1) // effective_outer_image_batch_size,
        desc="Cellpose-SAM image batches",
    ):

        chunk_imgs = [item[0] for item in chunk]
        preds, _, _ = model.eval(
            chunk_imgs,
            min_size=min_size,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold,
            batch_size=effective_batch_size,
        )

        for pred_not_scale, (_, path, oghw) in zip(preds, chunk):
            stem = Path(path).stem
            pred = resize_instance_mask_to_hw(pred_not_scale, hw=oghw)
            inst_path = input_dir / f"{stem}_inst.npy"
            np.save(str(inst_path), pred)
            out_paths.append(str(inst_path))
            print(f"[OK] {Path(path).name} -> {inst_path.name} (pred={pred.shape[0]}x{pred.shape[1]})")
  
    joint_measure_compute(
            rec=record,
            n_images=len(out_paths),
            outputs=out_paths,
            out_path=input_dir / "infer_record_cellpose_sam.json",
    )
    return out_paths


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run Cellpose on a test directory and write *_inst.npy predictions."
    )
    p.add_argument("--run_json", type=str, required=True, help="Path to run_config.json from training")
    p.add_argument("--input_dir", type=str, required=True, help="Directory containing test/run patches")
    p.add_argument("--batch_size", type=int, default=8, help="Cellpose eval/patch batch size.")
    p.add_argument("--inference_mode", choices=["all_images", "single_image", "batched"], default=None, help="all_images passes all images to one model.eval call; single_image uses one image per call; batched uses batch_size images per call unless --outer_image_batch_size is set.")
    p.add_argument("--outer_image_batch_size", type=int, default=None, help="Optional explicit number of images per model.eval call.")
    return p

def main(argv=None):
    args = build_parser().parse_args(argv)
    run_SAM(
        run_json=Path(args.run_json).expanduser().resolve(),
        input_dir=Path(args.input_dir).expanduser().resolve(),
        batch_size=int(args.batch_size),
        inference_mode=args.inference_mode,
        outer_image_batch_size=args.outer_image_batch_size,
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
