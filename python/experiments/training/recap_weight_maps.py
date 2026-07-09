from pathlib import Path
import os 

from zf_cht_cell_counter.training.weight_adj_area import (
    compute_pos_weight,
    calc_average_cell_diameter,
    make_and_save_weights_cv2_additive,
)

weight_mode = os.getenv("ALT_VAL_WEIGHTMAP", "sqrt").strip().lower()

BASE_DIR = Path(
    "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits"
).expanduser().resolve()

DOMAINS = ["keyence", "chem_screen", "combined"]
PARTITIONS = ["train", "test", "validation"]

def process_patch_dir(patch_dir: Path) -> None:
    if not patch_dir.exists():
        print(f"[SKIP] Missing directory: {patch_dir}")
        return

    print(f"[RUN] Processing: {patch_dir}")

    chosen_weight = compute_pos_weight(
        dir=str(patch_dir),
        mask_type="hspc",
        mask_suffix="_seg.npy",
        weight_mode=weight_mode,
    )

    avg_diam, ratio = calc_average_cell_diameter(
        str(patch_dir),
        cell_ext="_seg.npy",
    )
    avg_diam = float(avg_diam)

        make_and_save_weights_cv2_additive(
        str(patch_dir),
        sigma=avg_diam,
        maximum=chosen_weight,
        print_img=False,
        cell_ext="_seg.npy",
        new_ext="_weight.npy",
    )

    print(
        f"[DONE] {patch_dir.name}: "
        f"max_weight={chosen_weight:.4f}, avg_diam={avg_diam:.4f}"
    )

def main() -> None:
    for domain in DOMAINS:
        for partition in PARTITIONS:
            patch_dir = BASE_DIR / domain / "patches" / partition
            process_patch_dir(patch_dir)


if __name__ == "__main__":
    main()

from pathlib import Path

BASE_DIR = Path(
    "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits"
).expanduser().resolve()

DOMAINS = ["keyence", "chem_screen", "combined"]
PARTITIONS = ["train", "test", "validation"]

for domain in DOMAINS:
    for partition in PARTITIONS:
        patch_dir = BASE_DIR / domain / "patches" / partition

        if not patch_dir.exists():
            print(f"[SKIP] Missing directory: {patch_dir}")
            continue

        seg_files = sorted(patch_dir.glob("*_seg.npy"))
        missing = [
            seg_path.name
            for seg_path in seg_files
            if not seg_path.with_name(seg_path.name.replace("_seg.npy", "_weight.npy")).exists()
        ]

        print(f"\n[{domain} | {partition}]")
        if missing:
            for name in missing:
                print(name)
        else:
            print("No missing weight files.")
