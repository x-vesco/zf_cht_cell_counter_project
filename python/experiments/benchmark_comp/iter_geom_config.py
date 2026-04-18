from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Iterable
import numpy as np

from benchmark_utils import annot_agree_recreate, _load_seg_npy

NDIR=Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/chem_screen/three_quarter_hspc_aug_sweep_trainfxn").expanduser().resolve()
GDIR=Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits").expanduser().resolve()
k_gf = str(Path(GDIR / "keyence" / "geom_config.json"))
cs_gf = str(Path(GDIR / "chem_screen" / "geom_config.json"))
cbd_gf = str(Path(GDIR / "combined" / "geom_config.json"))

chem_screen_dirs = [
  str(NDIR / "chem_screen__combo_000"),
  str(NDIR / "chem_screen__combo_001"),
  str(NDIR / "chem_screen__combo_002"),
  str(NDIR / "chem_screen__combo_003"),
  str(NDIR / "chem_screen__combo_004"),
  str(NDIR / "chem_screen__combo_005"),
  str(NDIR / "chem_screen__combo_006"),
  str(NDIR / "chem_screen__combo_007")
]

def run_annot_agreement(chem_screen_dirs, geom_config):
    gcfg = Path(geom_config).expanduser().resolve()

    if not gcfg.exists():
        raise FileNotFoundError(f"Missing geom_config: {gcfg}")

    for raw_patch_dir in chem_screen_dirs:
        patch_dir = Path(raw_patch_dir).expanduser().resolve()

        if not patch_dir.exists():
            print(f"[SKIP] missing patch_dir: {patch_dir}")
            continue

        target_dir = patch_dir / "validation" / "patches"

        if not target_dir.exists():
            print(f"[SKIP] missing validation/patches: {target_dir}")
            continue

        print(f"[RUN] {patch_dir}")
        best_jsons = sorted(patch_dir.glob("best_*.json"))
        if best_jsons:
            cfg_json_path = best_jsons[-1]

        out_csv = annot_agree_recreate(
            patch_dir=target_dir,
            geom_config=gcfg,
            partition="validation",
            run_config_json=cfg_json_path
        )

        print(f"[DONE] {patch_dir} -> {out_csv}")

if __name__ == "__main__":
    run_annot_agreement(
        chem_screen_dirs=chem_screen_dirs,
        geom_config=cs_gf
    )
