"""Batch stitch/metrics recreation for multiple patch directories.

This helper loops over two patch-dir lists (keyence + chem_screen) and uses
an explicit geom_config for each domain.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Iterable
import numpy as np

from benchmark_utils import annot_agree_recreate, _load_seg_npy

ODIR=Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/gen_swp/patches").expanduser().resolve()
GDIR=Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits").expanduser().resolve()
k_gf = str(Path(GDIR / "keyence" / "geom_config.json"))
cs_gf = str(Path(GDIR / "chem_screen" / "geom_config.json"))
cbd_gf = str(Path(GDIR / "combined" / "geom_config.json"))

chem_screen_dirs = [
  str(Path(ODIR / "chem_screen" / "cellpose_sam_custom_sf_8" / "validation" / "cpsam_040726_lr5e-05_ft0.4_ct0.0")),
  str(Path(ODIR / "chem_screen" / "upd_gpu_cellpose_sam_custom_sf_8" / "validation" / "cpsam_070626_lr5e-05_ft0.4_ct0.0")),
  str(Path(ODIR / "chem_screen" / "stardist_75pct")),
]

chem_screen_dirs_new = [
    str(Path(ODIR / "chem_screen" / "upd_gpu_cellpose_sam_custom_sf_8" / "validation" / "cpsam_070626_lr5e-05_ft0.4_ct0.0"))
]
keyence_dirs = [
  str(Path(ODIR / "keyence" / "cellpose_sam_custom_sf_8" / "validation" / "cpsam_040726_lr5e-05_ft0.4_ct0.0")),
  str(Path(ODIR / "keyence" / "stardist_75pct")),
  str(Path(ODIR / "keyence" / "micro_sam_custom_sf_8")),

]
combined_dirs = [
  str(Path(ODIR / "combined" / "stardist_75pct")),
]

# chem_screen_dirs_new = [
#     str(ODIR / "chem_screen" / "micro_sam_custom_sf_8")
# ]
combined_dirs_new = [
    str(ODIR / "combined" / "cellpose_sam_custom_sf_8" / "validation" / "cpsam_041026_lr5e-05_ft0.4_ct0.0")
]

NDIR=Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/chem_screen/three_quarter_hspc_aug_sweep_trainfxn").expanduser().resolve()

# chem_screen_dirs = [
#   str(NDIR / "chem_screen__combo_000"),
#   str(NDIR / "chem_screen__combo_001"),
#   str(NDIR / "chem_screen__combo_002"),
#   str(NDIR / "chem_screen__combo_003"),
#   str(NDIR / "chem_screen__combo_004"),
#   str(NDIR / "chem_screen__combo_005"),
#   str(NDIR / "chem_screen__combo_006"),
#   str(NDIR / "chem_screen__combo_007")
# ]

def seed_patch_dir_from_original(patch_dir: Path, geom_config: Path, partition: str) -> None:
    with open(geom_config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    crop_and_rotated_dir = Path(cfg["crop_and_rotated_dir"]).expanduser().resolve()
    source_patch_dir = crop_and_rotated_dir.parent / "patches" / partition
    if not source_patch_dir.exists():
        fallback = crop_and_rotated_dir.parent / "patches" / partition
        if fallback.exists():
            source_patch_dir = fallback

    if not source_patch_dir.exists():
        print(f"[WARN] No source patch_dir found for seeding at {crop_and_rotated_dir.parent / partition}")
        return

    copied_seg = 0
    copied_png = 0
    copied_mask = 0
    created_inst = 0

    pngs = sorted(
        p for p in source_patch_dir.glob("*.png")
        if not p.name.endswith(("_mask.png", "_cellseg.png", "_croprot.png", "_full.png", "_overlap.png"))
    )
    for src_png in pngs:
        stem = src_png.stem
        dest_png = patch_dir / partition / src_png.name
        if not  dest_png.exists():
            shutil.copy2(src_png, dest_png)
            copied_png += 1

        src_mask = source_patch_dir / f"{stem}_mask.png"
        dest_mask = patch_dir / partition  / src_mask.name
        if not dest_mask.exists() and src_mask.exists():
            shutil.copy2(src_mask, dest_mask)
            copied_mask += 1

        src_seg = source_patch_dir / f"{stem}_seg.npy"
        dest_seg = patch_dir / partition  / src_seg.name
        if not dest_seg.exists() and src_seg.exists():
            shutil.copy2(src_seg, dest_seg)
            copied_seg += 1

            dest_inst = patch_dir / partition / f"{stem}_inst.npy"
            seg_np = _load_seg_npy(src_seg)
            np.save(dest_inst, np.zeros(seg_np.shape, dtype=np.int32))
            created_inst += 1
        else:
            print(f"[WARN] Missing source seg for {stem}, skipped empty inst creation")

    print(
        f"[SEED] {patch_dir.name}: png_copied={copied_png}, seg_copied={copied_seg}, "
        f"mask_copied={copied_mask}, empty_inst_created={created_inst}"
    )

def _run_domain(
    patch_dirs: Iterable[str],
    geom_config: str,
    partition: str,
    domain_name: str,
) -> None:
    gcfg = Path(geom_config).expanduser().resolve()
    if not gcfg.exists():
        raise FileNotFoundError(f"Missing geom_config for {domain_name}: {gcfg}")

    for raw_patch_dir in patch_dirs:
        patch_dir = Path(raw_patch_dir).expanduser().resolve()
        if not patch_dir.exists():
            print(f"[SKIP] {domain_name}: missing patch_dir {patch_dir}")
            continue

        print(f"[RUN] {domain_name}: patch_dir={patch_dir}")
        seed_patch_dir_from_original(patch_dir = patch_dir,
                                     geom_config = gcfg, 
                                     partition = partition
                                     )
                                     
        out_csv = annot_agree_recreate(
            patch_dir=patch_dir / partition,
            geom_config=gcfg,
            partition=partition,
        )
        print(f"[DONE] {domain_name}: {patch_dir} -> {out_csv}")


def main(argv: list[str] | None = None) -> int:
    
    # _run_domain(
    #     patch_dirs=keyence_dirs,
    #     geom_config=k_gf,
    #     partition="validation",
    #     domain_name="keyence",
    # )
    # _run_domain(
    #     patch_dirs=chem_screen_dirs,
    #     geom_config=cs_gf,
    #     partition="validation",
    #     domain_name="chem_screen",
    # )
    # _run_domain(
    #     patch_dirs=combined_dirs,
    #     geom_config=cbd_gf,
    #     partition="validation",
    #     domain_name="combined",
    # )
    _run_domain(
        patch_dirs=chem_screen_dirs_new,
        geom_config=cs_gf,
        partition="validation",
        domain_name="chem_screen",
    )    

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
