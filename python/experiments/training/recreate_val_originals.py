"""Collect original source images for validation files by matching stem names.

For each split type (``keyence`` and ``chem_screen``), this script scans:
    <search_dir>/<split_type>/validation

It then finds source images in one or more search directories by stem/root name and
copies the originals into:
    <output_dir>/<split_type>/...

Copied files keep the relative path below ``validation`` and are renamed to:
    relabel_<root><original_extension>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from typing import Iterable

SUPPORTED_IMAGE_EXTENSIONS = {".tif", ".tiff", ".png"}
SPLIT_TYPES = ("keyence", "chem_screen")

def normalize_extensions(extensions: Iterable[str]) -> set[str]:
    normalized = set()
    for ext in extensions:
        ext = ext.lower()
        if not ext.startswith("."):
            ext = f".{ext}"
        normalized.add(ext)
    return normalized

def iter_images(root: Path, valid_exts: set[str]) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in valid_exts and not path.stem.endswith("_mask"):
            yield path

def stem_without_relabel_prefix(path: Path) -> str:
    stem = path.stem
    return stem[len("relabel_") :] if stem.startswith("relabel_") else stem


def build_source_index(source_dirs: list[Path], valid_exts: set[str]) -> tuple[dict[str, Path], list[str]]:
    index: dict[str, Path] = {}
    duplicate_roots: list[str] = []

    for src_dir in source_dirs:
        for image_path in iter_images(src_dir, valid_exts):
            root = image_path.stem
            if root in index and index[root] != image_path:
                duplicate_roots.append(root)
                continue
            index[root] = image_path

    return index, sorted(set(duplicate_roots))


def collect_split(
    split_type: str,
    validation_dir: Path,
    source_dirs: list[Path],
    output_root: Path,
    valid_exts: set[str],
    dry_run: bool = False,
) -> tuple[int, int]:
    source_index, duplicate_roots = build_source_index(source_dirs=source_dirs, valid_exts=valid_exts)

    if duplicate_roots:
        print(
            f"[{split_type}] warning: {len(duplicate_roots)} duplicate source roots found. "
            "Using first match encountered."
        )

    copied_count = 0
    missing_count = 0

    for validation_image in iter_images(validation_dir, valid_exts):
        rel_path = validation_image.relative_to(validation_dir)
        root_name = stem_without_relabel_prefix(validation_image)

        matched_original = source_index.get(root_name)
        if matched_original is None:
            missing_count += 1
            print(f"[{split_type}] missing original for root '{root_name}' ({validation_image})")
            continue

        destination_dir = output_root / split_type / rel_path.parent
        destination_path = destination_dir / f"relabel_{root_name}{matched_original.suffix.lower()}"

        if dry_run:
            print(f"[dry-run][{split_type}] {matched_original} -> {destination_path}")
        else:
            destination_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(matched_original, destination_path)

        copied_count += 1

    return copied_count, missing_count


def validate_input_dirs(search_dir: Path, split_type: str, source_dirs: list[Path]) -> Path:
    validation_dir = search_dir / split_type / "all_img_split" / "validation"
    if not validation_dir.exists():
        raise FileNotFoundError(f"Validation directory does not exist: {validation_dir}")

    for source_dir in source_dirs:
        if not source_dir.exists():
            raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    return validation_dir

SEARCH_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits")
OUTPUT_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/second_annot_images/new_validation_splits_april")
DRY_RUN = False
K_SRC_DIRS = (
    Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024"),
    Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/07032024")
)
CS_SRC_DIRS = (
  Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/08292025_images_and_analysis"),
  Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/12092025_images_and_analysis/original_unedited"),
  Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_images/10_12_2024"),
  Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_images/11_08_2024/20x"),
)

def main() -> None:

    valid_exts = normalize_extensions(SUPPORTED_IMAGE_EXTENSIONS)
    search_dir = SEARCH_DIR.expanduser().resolve()
    output_dir = OUTPUT_DIR.expanduser().resolve()

    split_to_sources = {
        "keyence": [path.expanduser().resolve() for path in K_SRC_DIRS],
        "chem_screen": [path.expanduser().resolve() for path in CS_SRC_DIRS],
    }

    total_copied = 0
    total_missing = 0

    for split_type in SPLIT_TYPES:
        source_dirs = split_to_sources[split_type]
        validation_dir = validate_input_dirs(
            search_dir=search_dir,
            split_type=split_type,
            source_dirs=source_dirs,
        )
        copied, missing = collect_split(
            split_type=split_type,
            validation_dir=validation_dir,
            source_dirs=source_dirs,
            output_root=output_dir,
            valid_exts=valid_exts,
            dry_run=DRY_RUN,
        )
        total_copied += copied
        total_missing += missing
        print(f"[{split_type}] copied={copied}, missing={missing}")

    print(f"Done. total_copied={total_copied}, total_missing={total_missing}")

if __name__ == "__main__":
    main()
