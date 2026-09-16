from pathlib import Path

from zf_cht_cell_counter.utils.file_io import (
    _collect_model_input_paths,
)
from zf_cht_cell_counter.utils.viz import (
    save_stitched_seg_weight_panel,
)

from zf_cht_cell_counter.training.weight_adj_area import (
    compute_pos_weight,
    calc_average_cell_diameter,
    make_and_save_weights_cv2_additive,
)

stitched_dir = Path(
    "~/network/X/Labs/Blaser/share/shared_projects/"
    "AI_Manuscript_Images/output/own_lab_sweep/chem_screen/"
    "updated_hspc_aug_sweep/chem_screen__combo_006/"
    "validation/stitched"
).expanduser().resolve()

save_dir = stitched_dir / "panels"

chosen_weight = compute_pos_weight(dir = stitched_dir, 
                                   mask_type = "hspc", 
                                   mask_suffix = "_seg.npy", 
                                   )
avg_diam, ratio = calc_average_cell_diameter(dir=stitched_dir,
                                             cell_ext="_seg.npy") 
make_and_save_weights_cv2_additive(
  dir=stitched_dir,  
  sigma=avg_diam, 
  maximum=chosen_weight.detach().cpu().numpy(), 
  print_img=False, 
  cell_ext = "_seg.npy", 
  new_ext = "_weight.npy"
  )
  
print(f"Weights have been produced with a maximum of {chosen_weight} and average cell diameter of {avg_diam}")

PANEL_IMAGE_EXTS = {
    ".png",
    ".tif",
    ".tiff",
    ".jpg",
    ".jpeg",
}


def main() -> None:
    if not stitched_dir.is_dir():
        raise NotADirectoryError(
            f"Stitched directory does not exist: {stitched_dir}"
        )

    save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    base_images = sorted(
        Path(path)
        for path in _collect_model_input_paths(
            str(stitched_dir)
        )
        if Path(path).suffix.lower() in PANEL_IMAGE_EXTS
    )

    saved_count = 0

    for image_path in base_images:
        root_name = image_path.stem

        seg_path = image_path.with_name(
            f"{root_name}_seg.npy"
        )
        weight_path = image_path.with_name(
            f"{root_name}_weight.npy"
        )

        missing_files = [
            path.name
            for path in (seg_path, weight_path)
            if not path.is_file()
        ]

        if missing_files:
            print(
                f"Skipping {image_path.name}: missing "
                f"{', '.join(missing_files)}"
            )
            continue

        output_path = save_stitched_seg_weight_panel(
            file_path=image_path,
            save_dir=save_dir,
        )

        saved_count += 1
        print(f"Saved {output_path}")

    print(
        f"Finished: saved {saved_count} panels "
        f"to {save_dir}"
    )


if __name__ == "__main__":
    main()
