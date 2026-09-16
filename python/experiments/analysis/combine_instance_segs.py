#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path
import shutil
def _add_src_to_path():
    current_dir = os.path.dirname(__file__)
    src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

def _parse_tuple2(s: str) -> tuple[int, int]:
    parts = [p.strip() for p in s.replace(",", " ").split()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected two ints like '640,1286' or '640 1286', got: {s!r}")
    return (int(parts[0]), int(parts[1]))

def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="assemble_probs_per_dir",
        description="Run zf_cht_cell_counter.a03_cht_patch_proc.assemble_probs_per_dir on a directory.",
    )
    p.add_argument("--image_dir", required=True, type=Path, help="Directory of full images.")
    p.add_argument("--patch_dir", required=True, type=Path, help="Directory of patches/prob maps.")
    p.add_argument("--save_name", type=str, required=True, help="Save name for subdirectory")
    p.add_argument("--cht_final_dim", default="640,1286", type=_parse_tuple2,
                   help="Final (width,height) for CHT image space. e.g. 640,1286")
    p.add_argument("--json_path", type=Path, default=None,
                   help="Json for patch model for cellprob and med cell area")
    p.add_argument(
        "--no-validation",
        dest="validation",
        action="store_false",
        help="Disable validation mode."
    )
    p.add_argument("--cellprob_thresholds", nargs="+", type=float, default=[0.5],
                   help="One or more cellprob thresholds, e.g. 0.3 0.5 0.7")
    p.add_argument("--med_cell_area", type=float, default=None)
    p.add_argument("--ninety_five_perc_area", type=float, default=None)
    p.add_argument("--ext_interest", type=str, default="_inst.npy",
                   help="Extension/suffix to match instance masks/prob outputs.")
    p.add_argument("--cutoff", type=int, default=641)

    args = p.parse_args(argv)

    _add_src_to_path()
    from zf_cht_cell_counter.postproc.assemble import assemble_probs_per_dir
    from zf_cht_cell_counter.deployed_loops.run import run_unet

    image_dir = args.image_dir.expanduser().resolve()
    patch_dir = args.patch_dir.expanduser().resolve()
    if args.json_path is not None:
        import json
        json_path = args.json_path.expanduser().resolve()
        ## need to run if old model
        run_patch_dir = patch_dir.with_name(patch_dir.name + f"_{args.save_name}")
        shutil.copytree(patch_dir, run_patch_dir, dirs_exist_ok=True)
        
        with open(json_path, "r") as p:
            hdict = json.load(p)
            p95 = hdict["ninety_five_perc_area"]
            mca = hdict["med_cell_area"]
            model_path = hdict.get("model_path", None)
            if model_path is not None and model_path.endswith("_ckpt.pth"):
                ext_interest = "_probs.npy"
                cp_thresh = [hdict["best_threshold"]]
                 ## run unet on this new directory
                run_unet(
                    model_path=hdict["model_path"],
                    root_dir=run_patch_dir,
                    output_path=run_patch_dir,
                    aug_type=hdict["aug_type"],
                    rgb_to_grey=hdict["rgb_to_grey"],
                    med_cell_area=mca,
                    ninety_five_perc_area=p95,
                    batch_size=8,
                    fract_cell_threshold=0.7,
                    mask_type="hspc",
                    save_prob_maps=True,
                    nd2_chan=None,
                    nd2_rgb_index=None,
                    post_proc_rescale=None,
                )
                out_csv = assemble_probs_per_dir(
                            image_dir=image_dir,
                            patch_dir=run_patch_dir,
                            cht_final_dim=args.cht_final_dim,
                            validation=args.validation,
                            cellprob_thresholds=cp_thresh,
                            med_cell_area=mca,
                            ninety_five_perc_area=p95,
                            ext_interest=ext_interest,
                            target_sub_dir=args.save_name,
                            metric_save_name=args.save_name,
                            cutoff=args.cutoff,
                            )
            else:
                ext_interest = "_inst.npy"
                cp_thresh = [0.5]
                cutoff= hdict[cutoff]
    else:
        p95 = args.ninety_five_perc_area
        mca = args.med_cell_area
        ext_interest = args.ext_interest
        cp_thresh = args.cellprob_thresholds
        run_patch_dir = patch_dir

    out_csv = assemble_probs_per_dir(
                image_dir=image_dir,
                patch_dir=run_patch_dir,
                cht_final_dim=args.cht_final_dim,
                validation=args.validation,
                cellprob_thresholds=cp_thresh,
                med_cell_area=mca,
                ninety_five_perc_area=p95,
                ext_interest=ext_interest,
                target_sub_dir=args.save_name,
                metric_save_name=args.save_name,
                cutoff=args.cutoff,
                )


    print(out_csv)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
