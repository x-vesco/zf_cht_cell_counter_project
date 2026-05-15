from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from zf_cht_cell_counter.preproc.datasets import TailDataset


def _normalize(values: list[str]) -> set[str]:
    return {Path(v).stem for v in values}


def main() -> int:
    parser = argparse.ArgumentParser(description="Quick smoke test for TailDataset exclude_rootnames filtering.")
    parser.add_argument("--root-dir", help="Dataset root containing train/ and test/ subdirectories")
    parser.add_argument("--mask-type", default="hspc", choices=["hspc", "tail"])
    parser.add_argument("--dataset-type", default="train", choices=["train", "test", "validation"])
    parser.add_argument("--exclude", nargs="*", default=[], help="Root names (or filenames/paths) to exclude")
    parser.add_argument("--treatments", nargs="*", default=[], help="Treatment names from cs_drug_map.csv used to derive excludes")
    parser.add_argument("--matched-csv", default="~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/cs_drug_map.csv")
    parser.add_argument("--cs-root-dir", default="~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/patches")
    parser.add_argument("--aug-type", default="original")
    args = parser.parse_args()

    root_dir = args.root_dir
    exclude_values = list(args.exclude)
    if args.treatments:
        matched_csv = Path(args.matched_csv).expanduser().resolve()
        matched_df = pd.read_csv(matched_csv)
        matched_df_filt = matched_df[matched_df["treatment"].isin(args.treatments)].copy()
        exclude_values = sorted(set(matched_df_filt["root_name"].dropna().astype(str)))
        if root_dir is None:
            root_dir = str(Path(args.cs_root_dir).expanduser().resolve())

    if root_dir is None:
        raise ValueError("Provide --root-dir, or pass --treatments to use hspc_treatment_exclusion-style loading.")

    ds = TailDataset(
        root_path=root_dir,
        dataset_type=args.dataset_type,
        aug_type=args.aug_type,
        mask_type=args.mask_type,
        train_transform=False,
        train_aug_multiply=1,
        exclude_rootnames=exclude_values,
    )

    excluded = _normalize(exclude_values)
    kept_stems = {Path(img).stem for img, _ in ds.file_pairs}
    leaked = sorted(kept_stems.intersection(excluded))

    print(f"dataset_size={len(ds.file_pairs)}")
    print(f"excluded_requested={sorted(excluded)}")
    print(f"excluded_leaked={leaked}")

    if leaked:
        print("FAIL: Some excluded roots are still present.")
        return 1

    print("PASS: No excluded roots found in dataset file_pairs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
