#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

def _add_src_to_path():
    current_dir = os.path.dirname(__file__)
    src_path = os.path.abspath(os.path.join(current_dir, "..", "zf_cht_cell_counter", "src"))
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
    from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc

    image_dir = args.image_dir.expanduser().resolve()
    patch_dir = args.patch_dir.expanduser().resolve()

    out_csv = cht_proc.assemble_probs_per_dir(
        image_dir=image_dir,
        patch_dir=patch_dir,
        cht_final_dim=args.cht_final_dim,
        validation=args.validation,
        cellprob_thresholds=args.cellprob_thresholds,
        med_cell_area=args.med_cell_area,
        ninety_five_perc_area=args.ninety_five_perc_area,
        ext_interest=args.ext_interest,
        target_sub_dir=args.save_name,
        metric_save_name=args.save_name,
        cutoff=args.cutoff,
    )

    print(out_csv)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
