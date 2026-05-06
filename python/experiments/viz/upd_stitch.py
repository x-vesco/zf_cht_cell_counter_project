from zf_cht_cell_counter.eval.annotator_agreement import compute_annot_agreement_two_seg_dirs
from zf_cht_cell_counter.pipelines.inference_pipeline import create_inst_seg_from_probs_dir

from pathlib import Path

txt = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/gen_swp/val_overlap_paths.txt").expanduser().resolve()
hspc_jsons = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/gen_swp/all_best_jsons_own.txt").expanduser().resolve()

with open(str(txt)) as f:
    val_overlap_paths = [line.strip() for line in f]

with open(str(hspc_jsons)) as f:
    hspc_json_paths = [line.strip() for line in f]

# for path in hspc_json_paths:
#     path = Path(path).expanduser().resolve()
#     stch_dir = path.parent / "validation" / "stitched"
#     if path.exists() and stch_dir.exists():
#         create_inst_seg_from_probs_dir(
#             target_dir=stch_dir,
#             hspc_best_json_path=str(path),
#             )

for dir in val_overlap_paths:
    dirr = Path(dir).expanduser().resolve()
    print(dirr)
    if dirr.exists():
        compute_annot_agreement_two_seg_dirs(
            first_root_dir=dirr,
            second_root_dir=dirr,
            save_dir=dirr,
            img_type="re_run",
            first_annotator_name="konur",
            second_annotator_name="tool",
            threshold=0.5,
            first_suffix="_seg.npy",
            second_suffix="_inst.npy",
            second_prefix= "",
            save_overlap_img=True,
            )
    else:
        print(f"{dirr} skipped: couldn't find")
