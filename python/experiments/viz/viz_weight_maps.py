import json
from pathlib import Path

from zf_cht_cell_counter.config.model_setup import CS_GLOBAL_DEFAULT
from zf_cht_cell_counter.postproc.assemble import assemble_prob_maps
from zf_cht_cell_counter.utils.viz import save_stitched_seg_weight_panel

example_path = Path(
    "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/chem_screen/updated_hspc_aug_sweep/chem_screen__combo_007/validation/patches/M7_12092025_p05.png"
).expanduser().resolve()

save_dir = Path( "~/network/X/Labs/Blaser/staff/xavier/manuscripts/zf_im/figs/py_imgs").expanduser().resolve()
save_stitched_seg_weight_panel(
    file_path=example_path,
    save_dir=save_dir
    )
    
# patch_dir = example_path.parent.parent / "patches"
# stitch_root_name = example_path.stem
# stitched_dir = example_path.parent
# stitch_file_path = example_path
# save_dir = Path(
#     "~/network/X/Labs/Blaser/staff/xavier/manuscripts/zf_im/figs"
# ).expanduser().resolve()
# 
# def _read_json(path: str | Path) -> dict:
#     with Path(path).expanduser().resolve().open("r", encoding="utf-8") as f:
#         return json.load(f)
# 
# def _cs_assemble_prob_map_defaults() -> dict:
#     geom = _read_json(CS_GLOBAL_DEFAULT["manifest_hspc"])
#     hspc_model = _read_json(CS_GLOBAL_DEFAULT["model_hspc"])
#     image_dir = (
#         Path(CS_GLOBAL_DEFAULT["manifest_hspc"]).expanduser().resolve().parent
#         / "crop_and_rotated"
#         / "validation"
#     )
#     return {
#         "large_img_filepath": image_dir / f"{stitch_root_name}.png",
#         "large_img_dir": image_dir,
#         "cht_final_dim": 1286,
#         "cutoff": geom.get("cutoff"),
#         "rgb_to_grey": str(hspc_model.get("rgb_to_grey", "rgb")),
#         "aug_type": str(hspc_model.get("aug_type", "original")),
#     }
# 
# 
# if __name__ == "__main__":
#     cs_defaults = _cs_assemble_prob_map_defaults()
# 
#     # Stitch the one full image needed for this figure, then stitch its weight map.
#     assemble_prob_maps(
#         patch_dir=patch_dir,
#         target_dir=stitched_dir,
#         validation=True,
#         ext_interest="_probs.npy",
#         **cs_defaults,
#     )
#     assemble_prob_maps(
#         patch_dir=patch_dir,
#         target_dir=stitched_dir,
#         validation=True,
#         ext_interest="_weight.npy",
#         **cs_defaults,
#     )
# 
#     output_path = save_stitched_seg_weight_panel(
#         file_path=stitch_file_path,
#         save_dir=save_dir,
#     )
#     print(f"Saved stitched segmentation/weight panel to {output_path}")
