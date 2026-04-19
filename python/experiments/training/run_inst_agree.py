import argparse
from zf_cht_cell_counter.eval.annotator_agreement import compute_annot_agreement_two_seg_dirs

p = argparse.ArgumentParser()
p.add_argument("--first_root_dir", required=True)
p.add_argument("--second_root_dir", required=True)
p.add_argument("--save_dir", required=True)
p.add_argument("--img_type", default="validation")
p.add_argument("--first_annotator_name", default="konur")
p.add_argument("--second_annotator_name", default="computer")
p.add_argument("--threshold", type=float, default=0.5)
p.add_argument("--first_suffix", default="_seg.npy")
p.add_argument("--second_suffix", default="_inst.npy")
p.add_argument("--first_prefix", default="")
args = p.parse_args()

compute_annot_agreement_two_seg_dirs(
    first_root_dir=args.first_root_dir,
    second_root_dir=args.second_root_dir,
    save_dir=args.save_dir,
    img_type=args.img_type,
    first_annotator_name=args.first_annotator_name,
    second_annotator_name=args.second_annotator_name,
    threshold=args.threshold,
    first_suffix=args.first_suffix,
    second_suffix=args.second_suffix,
    first_prefix=args.first_prefix,
)
