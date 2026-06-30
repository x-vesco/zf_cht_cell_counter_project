import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from skimage.segmentation import relabel_sequential
import sys

from micro_sam.automatic_segmentation import get_predictor_and_segmenter, automatic_instance_segmentation

## to get correct 
current_dir = os.path.dirname(__file__)
experiments_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, experiments_dir)
from benchmark_comp.benchmark_utils import (
    RawResizeTransform, 
    img_rgb_to_tensor, 
    resize_instance_mask_to_hw,
    list_images, 
    load_run_bundle,
    start_inference_record,
    joint_measure_compute,
)
  
## my file not micro-sams
from ms_utils import tile_halo_from_patch, to_ais_format

# ---------------- run bundle ----------------

def pick_checkpoint(ckpt_dir: Path, which: str) -> Path:
    if which == "best":
        p = ckpt_dir / "best.pt"
    elif which == "latest":
        p = ckpt_dir / "latest.pt"
    else:
        # allow direct path
        p = Path(which)

    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p


# ---------------- inference ----------------
def run_inference(
    *,
    run_json: Path,
    input_dir: Path,
    checkpoint: str = "best",
    batch_size: int = 1,    
):
    record = start_inference_record(
        model_name="micro_sam",
        run_json=run_json,
        input_dir=input_dir,
        extra_config={"checkpoint": checkpoint, "batch_size": int(batch_size), "embedding_batch_size": int(batch_size)},
        )
    
    bundle = load_run_bundle(run_json)

    args = bundle["args"]
    derived = bundle.get("derived", {})

    # Reconstruct settings used during training
    model_type = derived.get("model_type", args.get("model_type", "vit_b_lm"))
    rgb_to_grey = derived.get("rgb_to_grey", args.get("rgb_to_grey", "pick_red"))
    final_hw = derived.get("final_hw", args.get("final_hw", None))
    scale_factor = derived.get("scale_factor", args.get("scale_factor", None))

    patch_shape = tuple(derived.get("patch_shape", [1, 512, 512]))
    tile_shape, halo = tile_halo_from_patch(patch_shape)

    # where checkpoints live (from your training convention)
    model_dir = Path(derived.get("model_dir_resolved", args.get("model_dir", "."))).expanduser().resolve()
    checkpoint_name = derived.get("checkpoint_name")
    if checkpoint_name is None:
        raise ValueError("run_config.json missing derived.checkpoint_name (needed to locate checkpoints).")
    ckpt_dir = model_dir / "checkpoints" / checkpoint_name

    ckpt_path = pick_checkpoint(ckpt_dir, checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    predictor, segmenter = get_predictor_and_segmenter(
        model_type=model_type,
        checkpoint=str(ckpt_path),
        device=device,
        is_tiled=(tile_shape is not None),
        )

    raw_transform = RawResizeTransform(
        rgb_to_grey=rgb_to_grey,
        final_hw=final_hw,
        scale_factor=scale_factor,
        model_family="micro_sam",        
    )

    exclude_png_suffixes = ("_mask.png", "_croprot.png", "_full.png")
    img_paths = list_images(input_dir, exclude_png_suffixes=exclude_png_suffixes)
    
    if len(img_paths) == 0:
        raise RuntimeError(f"No images found in {input_dir}")

    effective_batch_size = max(1, int(batch_size))
    print(
        f"[INFO] micro-SAM running {len(img_paths)} image(s) one at a time; "
        f"batch_size={effective_batch_size} is passed to automatic_instance_segmentation "
        "for embedding computation over tiles/z-planes and tiled decoder initialization."
    )
    
    out_paths = []
    for p in img_paths:
        chw_t = img_rgb_to_tensor(p, device=None, normalize01=False)  # CHW torch.float32
        H0, W0 = int(chw_t.shape[1]), int(chw_t.shape[2])

        img_np = raw_transform(chw_t)  # CHW numpy

        pred = automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            input_path=to_ais_format(img_np),
            ndim=2,
            tile_shape=tile_shape,
            halo=halo,
            batch_size=effective_batch_size,            
        ).astype(np.int32, copy=False)

        pred, _, _ = relabel_sequential(pred)
        pred = resize_instance_mask_to_hw(pred, (H0, W0))

        out_path = input_dir / f"{p.stem}_inst.npy"
        np.save(out_path, pred)
        out_paths.append(str(out_path))        
        print(f"[OK] {p.name} -> {out_path.name} (orig={H0}x{W0}, pred={pred.shape[0]}x{pred.shape[1]})")

    joint_measure_compute(
        rec=record,
        n_images=len(out_paths),
        outputs=out_paths,
        out_path=input_dir / "infer_record_micro_sam.json",
    )
    return out_paths
  
def build_parser():
    ap = argparse.ArgumentParser("run_micro_sam (inference)")
    ap.add_argument("--run_json", type=str, required=True, help="Path to run_config.json from training")
    ap.add_argument("--input_dir", type=str, required=True, help="Directory of images to segment")
    ap.add_argument("--checkpoint", type=str, default="best", help="best | latest | /path/to/weights.pt")
    ap.add_argument("--batch_size", type=int, default=1, help="Batch size for micro-SAM embedding computation over tiles/z-planes and tiled decoder initialization.")
    return ap

def main(argv=None):
    args = build_parser().parse_args(argv)
    run_inference(
        run_json=Path(args.run_json),
        input_dir=Path(args.input_dir).expanduser().resolve(),
        checkpoint=args.checkpoint,
        batch_size=int(args.batch_size),        
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
