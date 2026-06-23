import os
import sys
import random
import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm
from cellpose import models

random.seed(43210)

# prepend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(
    os.path.join(current_dir, "..", "..", "..", "zf_cht_cell_counter", "src")
)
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


def run_SAM(*, run_json: Path, input_dir: Path, batch_size: int = 8):
    record = start_inference_record(
          model_name="cellpose_sam",
          run_json=run_json,
          input_dir=input_dir,
          extra_config={"batch_size": int(batch_size)},          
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

    preds, _, _ = model.eval(
        imgs,
        min_size=min_size,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        batch_size=int(batch_size),        
    )

    out_paths = []
    for img, pred_not_scale, path, oghw in tqdm(
        zip(imgs, preds, img_paths, orig_hw),
        total=len(imgs)
    ):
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
    p.add_argument("--batch_size", type=int, default=8, help="Cellpose eval batch size")    
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_SAM(
        run_json=Path(args.run_json).expanduser().resolve(),
        input_dir=Path(args.input_dir).expanduser().resolve(),
        batch_size=int(args.batch_size),        
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
