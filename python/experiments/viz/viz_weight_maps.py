from pathlib import Path
from zf_cht_cell_counter.utils.viz import save_stitched_seg_weight_panel

file_path = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/chem_screen/updated_hspc_aug_sweep/chem_screen__combo_000/validation/patches/B5_12092025_p05.png").expanduser().resolve()
save_dir = Path("~/network/X/Labs/Blaser/staff/xavier/manuscripts/zf_im/figs").expanduser().resolve()

save_stitched_seg_weight_panel(
    file_path=file_path,
    save_dir=save_dir,
    )
