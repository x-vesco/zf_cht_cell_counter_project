"""Dataset characterization utilities for manuscript split-composition tables.

The functions in this module summarize a dataset directory organized as::

    dataset_root/
      train/
      test/          # in-training tuning / validation split in this project
      validation/    # independent held-out test split in this project

They intentionally report the on-disk split names and the manuscript role names to
avoid the common ML-paper ambiguity where ``test`` and ``validation`` are used
oppositely across projects.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from skimage.measure import label as connected_component_label

from zf_cht_cell_counter.preproc.datasets import InferenceDataset
from zf_cht_cell_counter.utils.image_io import _load_seg_mask, load_binary_cht


DEFAULT_SPLIT_ROLE_MAP: dict[str, str] = {
    "train": "train",
    "test": "tuning",
    "validation": "independent_test",
}

DEFAULT_DATE_REGEXES: tuple[str, ...] = (
    # Examples: 10.10.25, 10.24.25, 10.10.2025.
    r"(?<!\d)(?P<date>\d{1,2}[.]\d{1,2}[.]\d{2,4})(?!\d)",
    # Examples: P9_08292025, P9-08292025.
    r"(?P<prefix>P\d+)[_-](?P<date>\d{8})(?!\d)",
    # Examples: runx_mcherry_inX_mtd_96hpf_07022024_red_41.png.
    r"(?<!\d)(?P<date>\d{8})(?!\d)",
    # Examples: 2025-08-29, 2025_08_29.
    r"(?<!\d)(?P<date>\d{4}[-_]\d{2}[-_]\d{2})(?!\d)",
)

SEG_MASK_SUFFIXES: tuple[str, ...] = (
    "_seg.npy",
    "_seg_masks.npy",
    "_masks.npy",
    "_cellseg.npy",
)

DEFAULT_IMAGING_TIME = "72hpf"
IMAGING_TIME_REGEX = r"(?P<imaging_time>\d+)\s*(?P<time_unit>[hd]pf)(?=$|[^A-Za-z0-9])"
TREATMENT_SOURCE_CHOICES = ("filename", "csv", "all_untreated")

@dataclass(frozen=True)
class DatasetCharacterization:
    """Container returned by :func:`characterize_dataset_directory`."""

    dataset_name: str
    dataset_root: Path
    split_summary: pd.DataFrame
    image_summary: pd.DataFrame
    cell_size_summary: pd.DataFrame
    recommendations: list[str] = field(default_factory=list)
    output_paths: dict[str, Path] = field(default_factory=dict)

    def to_csv(self, output_dir: str | Path, prefix: str | None = None) -> dict[str, Path]:
        """Write all characterization tables to CSV files.

        Parameters
        ----------
        output_dir:
            Directory where CSV files should be written. Absolute paths are
            honored directly; relative paths are written under ``dataset_root``.
        prefix:
            Optional filename prefix. Defaults to ``dataset_name``.

        Returns
        -------
        dict[str, Path]
            Paths keyed by ``split_summary``, ``image_summary``, and
            ``cell_size_summary``.
        """

        out = _resolve_output_dir(output_dir, self.dataset_root)
        out.mkdir(parents=True, exist_ok=True)
        safe_prefix = _safe_filename(prefix or self.dataset_name)
        paths = {
            "split_summary": out / f"{safe_prefix}_split_summary.csv",
            "image_summary": out / f"{safe_prefix}_image_summary.csv",
            "cell_size_summary": out / f"{safe_prefix}_cell_size_summary.csv",
        }
        self.split_summary.to_csv(paths["split_summary"], index=False)
        self.image_summary.to_csv(paths["image_summary"], index=False)
        self.cell_size_summary.to_csv(paths["cell_size_summary"], index=False)
        _verify_written_paths(paths)
        object.__setattr__(self, "output_paths", paths)
        return paths

    def to_json(self, output_path: str | Path) -> Path:
        """Write a compact JSON representation of the characterization."""

        out = Path(output_path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset_name": self.dataset_name,
            "dataset_root": str(self.dataset_root),
            "recommendations": self.recommendations,
            "output_paths": {name: str(path) for name, path in self.output_paths.items()},
            "split_summary": self.split_summary.to_dict(orient="records"),
            "image_summary": self.image_summary.to_dict(orient="records"),
            "cell_size_summary": self.cell_size_summary.to_dict(orient="records"),
        }
        out.write_text(json.dumps(payload, indent=2, default=_json_default))
        return out


def characterize_dataset_directory(
    dataset_dir: str | Path,
    dataset_name: str | None = None,
    *,
    split_role_map: Mapping[str, str] | None = None,
    date_regexes: Sequence[str] | None = None,
    include_default_date_regexes: bool = True,
    treatment_regex: str | None = None,
    treatment_patterns: Mapping[str, str] | None = None,
    treatment_csv: str | Path | None = None,
    treatment_source: str = "filename",
    treatment_root_name_col: str = "root_name",
    treatment_col: str = "treatment",
    genotype_regex: str | None = None,
    genotype_patterns: Mapping[str, str] | None = None,
    default_genotype: str | None = None,    
    default_treatment: str | None = None,
    default_imaging_time: str = DEFAULT_IMAGING_TIME,    
    seg_mask_suffixes: Sequence[str] = SEG_MASK_SUFFIXES,
    aug_type: str = "none",
    cutoff_small: int | None = None,
    cutoff_large: int | None = None,
    direction: str = "below",
    nd2_chan: str | None = "G",
    nd2_rgb_index: str | None = "GR",
    rgb_to_grey: str = "rgb",
    exclude_rootnames: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
    verbose: bool = True,
    print_every: int = 25,
) -> DatasetCharacterization:
    """Characterize a ``train/``, ``test/``, ``validation/`` dataset directory.

    The default split semantics match this project: ``train/`` is model fitting,
    ``test/`` is in-training tuning/validation, and ``validation/`` is the
    independent held-out test set. The returned split table is suitable as a
    starting point for a manuscript supplementary table describing dataset
    composition and split balance.

    Parameters
    ----------
    dataset_dir:
        Root directory containing split subdirectories.
    dataset_name:
        Human-readable dataset label. Defaults to the directory name.
    split_role_map:
        Mapping from on-disk split directory names to manuscript roles. Defaults
        to ``{"train": "train", "test": "tuning", "validation":
        "independent_test"}``.
    date_regexes:
        Optional regular expressions used to extract imaging dates from
        filenames. Each pattern may define a named ``date`` group. If omitted,
        defaults include filenames such as ``P9_08292025`` and
        ``runx_mcherry_inX_mtd_96hpf_07022024_red_41.png``.
    include_default_date_regexes:
        If ``True``, append the default date regexes after any user-provided
        ``date_regexes``. This keeps broad date extraction working when a custom
        pattern is too narrow for part of a mixed dataset. Set to ``False`` to
        use only the supplied custom regexes.
    treatment_regex:
        Optional regular expression used to extract treatment labels. A named
        ``treatment`` group is preferred; otherwise the first capture group is
        used.
    treatment_patterns:
        Optional mapping of treatment labels to regular expressions. The first
        matching label is assigned to each filename.
    treatment_csv:
        Optional CSV mapping image ``root_name`` values to treatment labels. This
        supports Chem Screen maps produced by
        ``python/experiments/training/create_drug_curve_files.py``.
    treatment_source:
        Treatment assignment mode. Use ``"filename"`` for regex/pattern matching,
        ``"csv"`` to match ``treatment_csv`` by root name, or
        ``"all_untreated"`` to mark every image as untreated.
    treatment_root_name_col:
        Root-name column in ``treatment_csv``.
    treatment_col:
        Treatment-label column in ``treatment_csv``.
    default_treatment:
        Fallback treatment when no filename or CSV match is found. If omitted,
        unmatched images remain blank except in ``"all_untreated"`` mode.
    default_imaging_time:
        Imaging-time label used when a filename does not contain an hpf token.
        Defaults to ``"72hpf"``.        
    seg_mask_suffixes:
        Candidate instance-mask suffixes searched beside each image base.
    output_dir:
        Optional directory where CSV summaries are written. Absolute paths are
        honored directly; relative paths are resolved under ``dataset_dir`` so
        results are saved inside the characterized dataset tree instead of the
        current Python working directory.
    verbose:
        If ``True``, print progress and diagnostic information while walking
        splits, loading masks, and writing outputs. This is intentionally
        ``True`` by default so missing split folders or masks are visible when
        running interactively.
    print_every:
        Print an image-level progress message every N images per split when
        ``verbose`` is enabled. Set to ``0`` to suppress periodic image-level
        progress while keeping split-level diagnostics.

    Returns
    -------
    DatasetCharacterization
        DataFrames for split-level, image-level, and cell-size-level summaries.
    """

    root = Path(dataset_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    roles = dict(split_role_map or DEFAULT_SPLIT_ROLE_MAP)
    dataset_label = dataset_name or root.name
    date_regexes_to_try = _combine_date_regexes(date_regexes, include_default_date_regexes)
    treatment_lookup = _load_treatment_lookup(
        treatment_csv,
        treatment_source=treatment_source,
        root_name_col=treatment_root_name_col,
        treatment_col=treatment_col,
    )
    _print_if(
        verbose,
        f"[dataset_characterization] Starting dataset='{dataset_label}' root='{root}'",
    )
    _print_if(
        verbose,
        "[dataset_characterization] Split mapping: "
        + ", ".join(f"{split}->{role}" for split, role in roles.items()),
    )
    _print_if(
        verbose,
        "[dataset_characterization] Date regexes: " + "; ".join(date_regexes_to_try),
    )
    _print_if(
            verbose,
            f"[dataset_characterization] Treatment source: {treatment_source}"
            + (f" ({len(treatment_lookup)} CSV root_name match(es))" if treatment_lookup else ""),
        )
    image_rows: list[dict[str, Any]] = []
    cell_rows: list[dict[str, Any]] = []
    missing_splits: list[str] = []

    for split_name, split_role in roles.items():
        split_dir = root / split_name
        _print_if(
            verbose,
            f"[dataset_characterization] Checking split='{split_name}' "
            f"role='{split_role}' dir='{split_dir}'",
        )
        if not split_dir.exists():
            missing_splits.append(split_name)
            _print_if(
                verbose,
                f"[dataset_characterization] WARNING: split dir missing: {split_dir}",
            )
            continue
        try:
            dataset = InferenceDataset(
                image_dir=str(split_dir),
                aug_type=aug_type,
                cutoff_small=cutoff_small,
                cutoff_large=cutoff_large,
                direction=direction,
                nd2_chan=nd2_chan,
                nd2_rgb_index=nd2_rgb_index,
                rgb_to_grey=rgb_to_grey,
                exclude_rootnames=list(exclude_rootnames or []),
            )
        except Exception as exc:
            _print_if(
                verbose,
                f"[dataset_characterization] ERROR: could not initialize "
                f"InferenceDataset for split='{split_name}' dir='{split_dir}': {exc}",
            )
            raise
        split_image_count = len(dataset)
        _print_if(
            verbose,
            f"[dataset_characterization] Found {split_image_count} image(s) in "
            f"split='{split_name}' after InferenceDataset filtering",
        )
        if verbose and split_image_count:
            preview = ", ".join(Path(p).name for p in dataset.image_paths[:5])
            suffix = " ..." if split_image_count > 5 else ""
            _print_if(verbose, f"[dataset_characterization] Preview split='{split_name}': {preview}{suffix}")

        split_seg_missing = 0
        split_cht_missing = 0
        split_date_missing = 0
        split_cells = 0
        for idx in range(len(dataset)):
            _img, img_path, _padding, wh_og_dim = dataset[idx]
            path = Path(img_path)
            width = int(wh_og_dim[0].item())
            height = int(wh_og_dim[1].item())
            base = path.with_suffix("")

            seg_mask_path = _find_existing_suffix(base, seg_mask_suffixes)
            if seg_mask_path is None:
                split_seg_missing += 1
                _print_if(
                    verbose and split_seg_missing <= 5,
                    f"[dataset_characterization] WARNING: no HSPC seg mask for "
                    f"split='{split_name}' image='{path.name}'. Tried suffixes={list(seg_mask_suffixes)}",
                )
            seg_metrics = _summarize_instance_mask(seg_mask_path)
            if not pd.isna(seg_metrics["n_instances"]):
                split_cells += int(seg_metrics["n_instances"])
            if seg_metrics["cell_sizes_px"]:
                for cell_index, cell_size in enumerate(seg_metrics["cell_sizes_px"], start=1):
                    cell_rows.append(
                        {
                            "dataset_name": dataset_label,
                            "split_dir": split_name,
                            "split_role": split_role,
                            "image_name": path.name,
                            "cell_index": cell_index,
                            "cell_size_px": int(cell_size),
                        }
                    )

            cht_mask, cht_path = load_binary_cht(str(base), dtype=np.uint8)
            if cht_path is None:
                split_cht_missing += 1
                _print_if(
                    verbose and split_cht_missing <= 5,
                    f"[dataset_characterization] WARNING: no CHT mask for "
                    f"split='{split_name}' image='{path.name}'",
                )
            cht_area_px = int(np.count_nonzero(cht_mask)) if cht_mask is not None else np.nan
            image_area_px = int(height * width)
            date_value = extract_first_match(path.name, date_regexes_to_try, group_name="date")
            if date_value is None:
                split_date_missing += 1
                _print_if(
                    verbose and split_date_missing <= 5,
                    f"[dataset_characterization] WARNING: no imaging date matched for "
                    f"split='{split_name}' image='{path.name}'. Date regexes={date_regexes_to_try}",
                )
            imaging_time = extract_imaging_time(path.name, default=default_imaging_time)
            treatment_value = resolve_treatment(
                path,
                treatment_source=treatment_source,
                treatment_lookup=treatment_lookup,
                treatment_regex=treatment_regex,
                treatment_patterns=treatment_patterns,
                default_treatment=default_treatment,                
            )
            genotype_value = extract_genotype(
                path.name,
                genotype_regex=genotype_regex,
                genotype_patterns=genotype_patterns,
                default_genotype=default_genotype,
            )
            
            if verbose and print_every > 0 and (idx + 1 == 1 or (idx + 1) % print_every == 0 or idx + 1 == split_image_count):
                _print_if(
                    True,
                    f"[dataset_characterization] Processed {idx + 1}/{split_image_count} "
                    f"images in split='{split_name}' latest='{path.name}' "
                    f"HSPCs={seg_metrics['n_instances']} HxW={height}x{width} "
                    f"date={date_value} imaging_time={imaging_time} treatment={treatment_value}",
                )

            image_rows.append(
                {
                    "dataset_name": dataset_label,
                    "split_dir": split_name,
                    "split_role": split_role,
                    "image_name": path.name,
                    "image_path": str(path),
                    "imaging_time": imaging_time,                    
                    "height_px": height,
                    "width_px": width,
                    "image_area_px": image_area_px,
                    "hw": f"{height}x{width}",
                    "imaging_date": date_value,
                    "treatment": treatment_value,
                    "genotype": genotype_value,                    
                    "seg_mask_path": str(seg_mask_path) if seg_mask_path else None,
                    "has_seg_mask": seg_mask_path is not None,
                    "hspc_instances": seg_metrics["n_instances"],
                    "mean_cell_size_px": seg_metrics["mean_cell_size_px"],
                    "median_cell_size_px": seg_metrics["median_cell_size_px"],
                    "min_cell_size_px": seg_metrics["min_cell_size_px"],
                    "max_cell_size_px": seg_metrics["max_cell_size_px"],
                    "total_hspc_area_px": seg_metrics["total_cell_area_px"],
                    "hspc_area_fraction": _safe_divide(seg_metrics["total_cell_area_px"], image_area_px),
                    "cht_mask_path": str(cht_path) if cht_path else None,
                    "has_cht_mask": cht_path is not None,
                    "cht_area_px": cht_area_px,
                    "cht_area_fraction": _safe_divide(cht_area_px, image_area_px),
                }
            )

        _print_if(
            verbose,
            f"[dataset_characterization] Completed split='{split_name}': "
            f"images={split_image_count}, HSPC_instances={split_cells}, "
            f"missing_seg_masks={split_seg_missing}, missing_cht_masks={split_cht_missing}, "
            f"missing_dates={split_date_missing}",
        )

    image_summary = pd.DataFrame(image_rows)
    cell_size_summary = pd.DataFrame(cell_rows)
    split_summary = _build_split_summary(image_summary, cell_size_summary, dataset_label, roles)
    recommendations = _reporting_recommendations(missing_splits)

    result = DatasetCharacterization(
        dataset_name=dataset_label,
        dataset_root=root,
        split_summary=split_summary,
        image_summary=image_summary,
        cell_size_summary=cell_size_summary,
        recommendations=recommendations,
    )
    _print_if(
        verbose,
        f"[dataset_characterization] Finished dataset='{dataset_label}': "
        f"images={len(image_summary)}, cell_size_rows={len(cell_size_summary)}",
    )
    if verbose:
        _print_if(True, "[dataset_characterization] Split summary:")
        _print_if(True, split_summary.to_string(index=False))
    if output_dir is not None:
        csv_paths = result.to_csv(output_dir)
        _print_if(
            verbose,
            "[dataset_characterization] Wrote CSV tables under "
            f"output_dir='{_resolve_output_dir(output_dir, root)}': "
            + ", ".join(
                f"{name}={path} ({path.stat().st_size} bytes)" for name, path in csv_paths.items()
            ),
        )
    return result


def _print_if(enabled: bool, message: str) -> None:
    if enabled:
        print(message, flush=True)


def _resolve_output_dir(output_dir: str | Path, dataset_root: Path) -> Path:
    """Resolve output directories consistently for table writes.

    Absolute paths are used as supplied. Relative paths are interpreted relative
    to the characterized dataset root, not the Python process working directory,
    so ``output_dir="tables"`` writes to ``dataset_root/tables``.
    """

    return Path(output_dir).expanduser().resolve()

def _verify_written_paths(paths: Mapping[str, Path]) -> None:
    """Raise a clear error if a requested output file was not written."""

    missing = [f"{name}={path}" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Expected CSV output file(s) were not written: " + ", ".join(missing))


def _combine_date_regexes(
    date_regexes: Sequence[str] | None,
    include_default_date_regexes: bool,
) -> tuple[str, ...]:
    """Return user date regexes plus optional defaults, preserving order."""

    combined: list[str] = []
    if date_regexes:
        combined.extend(date_regexes)
    if include_default_date_regexes:
        combined.extend(DEFAULT_DATE_REGEXES)

    deduped: list[str] = []
    for pattern in combined:
        if pattern not in deduped:
            deduped.append(pattern)
    return tuple(deduped)

def extract_first_match(
    text: str,
    regexes: Sequence[str],
    *,
    group_name: str | None = None,
) -> str | None:
    """Return the first regex match from text, supporting named groups."""

    for pattern in regexes:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        if group_name and group_name in match.groupdict():
            return match.group(group_name)
        if match.groups():
            return match.group(1)
        return match.group(0)
    return None

def extract_imaging_time(text: str, *, default: str = DEFAULT_IMAGING_TIME) -> str:
    """Extract an hpf or dpf imaging-time token from a filename."""

    match = re.search(IMAGING_TIME_REGEX, text, flags=re.IGNORECASE)
    if not match:
        return default
    return f"{match.group('imaging_time')}{match.group('time_unit').lower()}"

def resolve_treatment(
    path: str | Path,
    *,
    treatment_source: str = "filename",
    treatment_lookup: Mapping[str, str] | None = None,
    treatment_regex: str | None = None,
    treatment_patterns: Mapping[str, str] | None = None,
    default_treatment: str | None = None,
) -> str | None:
    """Resolve a treatment label from all-untreated, CSV, or filename matching."""

    if treatment_source == "all_untreated":
        return "untreated"
    path = Path(path)
    if treatment_source == "csv":
        treatment = (treatment_lookup or {}).get(path.with_suffix("").name)
        return treatment if treatment is not None else default_treatment
    treatment = extract_treatment(
        path.name,
        treatment_regex=treatment_regex,
        treatment_patterns=treatment_patterns,
    )
    return treatment if treatment is not None else default_treatment

def extract_genotype(
    text: str,
    *,
    genotype_regex: str | None = None,
    genotype_patterns: Mapping[str, str] | None = None,
    default_genotype: str | None = None,
) -> str | None:
    """Extract a genotype label from a filename using user-provided patterns."""

    if genotype_patterns:
        for label, pattern in genotype_patterns.items():
            if re.search(pattern, text, flags=re.IGNORECASE):
                return label

    if genotype_regex:
        match = re.search(genotype_regex, text, flags=re.IGNORECASE)
        if match:
            if "genotype" in match.groupdict():
                return match.group("genotype")
            if match.groups():
                return match.group(1)
            return match.group(0)

    return default_genotype

def extract_treatment(
    text: str,
    *,
    treatment_regex: str | None = None,
    treatment_patterns: Mapping[str, str] | None = None,
) -> str | None:
    """Extract a treatment label from a filename using user-provided patterns."""

    if treatment_patterns:
        for label, pattern in treatment_patterns.items():
            if re.search(pattern, text, flags=re.IGNORECASE):
                return label
    if treatment_regex:
        match = re.search(treatment_regex, text, flags=re.IGNORECASE)
        if match:
            if "treatment" in match.groupdict():
                return match.group("treatment")
            if match.groups():
                return match.group(1)
            return match.group(0)
    return None

def _load_treatment_lookup(
    treatment_csv: str | Path | None,
    *,
    treatment_source: str,
    root_name_col: str,
    treatment_col: str,
) -> dict[str, str]:
    """Load a root_name -> treatment map from an optional treatment CSV."""

    if treatment_source not in TREATMENT_SOURCE_CHOICES:
        raise ValueError(
            f"treatment_source must be one of {TREATMENT_SOURCE_CHOICES}, got {treatment_source!r}"
        )
    if treatment_source != "csv":
        return {}
    if treatment_csv is None:
        raise ValueError("treatment_csv is required when treatment_source='csv'")

    csv_path = Path(treatment_csv).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"treatment_csv does not exist: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [col for col in (root_name_col, treatment_col) if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) in {csv_path}: {', '.join(missing)}")

    lookup: dict[str, str] = {}
    for row in df[[root_name_col, treatment_col]].dropna().itertuples(index=False):
        root_name = str(row[0]).strip()
        treatment = str(row[1]).strip()
        if root_name and treatment:
            lookup[root_name] = treatment
    return lookup

def _find_existing_suffix(base: Path, suffixes: Sequence[str]) -> Path | None:
    for suffix in suffixes:
        candidate = Path(f"{base}{suffix}")
        if candidate.exists():
            return candidate
    return None


def _summarize_instance_mask(mask_path: Path | None) -> dict[str, Any]:
    if mask_path is None:
        return {
            "n_instances": np.nan,
            "cell_sizes_px": [],
            "mean_cell_size_px": np.nan,
            "median_cell_size_px": np.nan,
            "min_cell_size_px": np.nan,
            "max_cell_size_px": np.nan,
            "total_cell_area_px": np.nan,
        }
    mask = _load_seg_mask(str(mask_path))
    if mask.ndim == 3:
        mask = np.squeeze(mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D instance mask for {mask_path}, got {mask.shape}")
    mask = np.asarray(mask)
    positive = mask > 0
    if not np.any(positive):
        sizes = np.array([], dtype=np.int64)
    else:
        labels = np.unique(mask[positive])
        if labels.size == 1 and labels[0] == 1:
            relabeled = connected_component_label(positive, connectivity=1)
            sizes = np.bincount(relabeled.ravel())[1:]
        else:
            sizes = np.array([np.count_nonzero(mask == label_id) for label_id in labels], dtype=np.int64)
    return {
        "n_instances": int(sizes.size),
        "cell_sizes_px": sizes.astype(int).tolist(),
        "mean_cell_size_px": _nan_if_empty(sizes, np.mean),
        "median_cell_size_px": _nan_if_empty(sizes, np.median),
        "min_cell_size_px": _nan_if_empty(sizes, np.min),
        "max_cell_size_px": _nan_if_empty(sizes, np.max),
        "total_cell_area_px": int(sizes.sum()) if sizes.size else 0,
    }


def _build_split_summary(
    image_summary: pd.DataFrame,
    cell_size_summary: pd.DataFrame,
    dataset_name: str,
    roles: Mapping[str, str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    all_image_count = int(len(image_summary))
    for split_name, split_role in roles.items():
        split_df = image_summary[image_summary["split_dir"] == split_name] if not image_summary.empty else pd.DataFrame()
        cell_df = cell_size_summary[cell_size_summary["split_dir"] == split_name] if not cell_size_summary.empty else pd.DataFrame()
        rows.append(_summarize_split(dataset_name, split_name, split_role, split_df, cell_df, all_image_count))
    rows.append(_summarize_split(dataset_name, "all", "all", image_summary, cell_size_summary, all_image_count))
    return pd.DataFrame(rows)


def _summarize_split(
    dataset_name: str,
    split_name: str,
    split_role: str,
    split_df: pd.DataFrame,
    cell_df: pd.DataFrame,
    total_images_all_splits: int,
) -> dict[str, Any]:
    n_images = int(len(split_df))
    hspc_counts = split_df["hspc_instances"].dropna() if "hspc_instances" in split_df else pd.Series(dtype=float)
    cell_sizes = cell_df["cell_size_px"].dropna() if "cell_size_px" in cell_df else pd.Series(dtype=float)
    height_px = pd.to_numeric(split_df.get("height_px", pd.Series(dtype=float)), errors="coerce").dropna()
    width_px = pd.to_numeric(split_df.get("width_px", pd.Series(dtype=float)), errors="coerce").dropna()
    cht_area_px = pd.to_numeric(split_df.get("cht_area_px", pd.Series(dtype=float)), errors="coerce").dropna()
    cht_area_fraction = pd.to_numeric(split_df.get("cht_area_fraction", pd.Series(dtype=float)), errors="coerce").dropna()
    hw_distribution = _value_count_string(split_df.get("hw", pd.Series(dtype=str)))
    date_distribution = _value_count_string(split_df.get("imaging_date", pd.Series(dtype=str)))
    treatment_distribution = _value_count_string(split_df.get("treatment", pd.Series(dtype=str)))
    genotype_distribution = _value_count_string(split_df.get("genotype", pd.Series(dtype=str)))    
    imaging_time_distribution = _value_count_string(split_df.get("imaging_time", pd.Series(dtype=str)))    

    return {
        "dataset_name": dataset_name,
        "split_dir": split_name,
        "split_role": split_role,
        "images": n_images,
        "total_images_all_splits": total_images_all_splits,
        "image_percent_of_dataset": _safe_divide(100 * n_images, total_images_all_splits),
        "hspc_instances_total": int(hspc_counts.sum()) if not hspc_counts.empty else np.nan,
        "hspc_instances_mean_per_image": _series_stat(hspc_counts, "mean"),
        "hspc_instances_sd_per_image": _series_stat(hspc_counts, "std"),
        "hspc_instances_median_per_image": _series_stat(hspc_counts, "median"),
        "hspc_instances_min_per_image": _series_stat(hspc_counts, "min"),
        "hspc_instances_max_per_image": _series_stat(hspc_counts, "max"),
        "cell_size_px_mean": _series_stat(cell_sizes, "mean"),
        "cell_size_px_sd": _series_stat(cell_sizes, "std"),
        "cell_size_px_median": _series_stat(cell_sizes, "median"),
        "cell_size_px_min": _series_stat(cell_sizes, "min"),
        "cell_size_px_max": _series_stat(cell_sizes, "max"),
        "height_px_mean": _series_stat(height_px, "mean"),
        "height_px_sd": _series_stat(height_px, "std"),
        "width_px_mean": _series_stat(width_px, "mean"),
        "width_px_sd": _series_stat(width_px, "std"),
        "hw_distribution": hw_distribution,
        "cht_area_px_mean": _series_stat(cht_area_px, "mean"),
        "cht_area_px_sd": _series_stat(cht_area_px, "std"),
        "cht_area_fraction_mean": _series_stat(cht_area_fraction, "mean"),
        "cht_area_fraction_sd": _series_stat(cht_area_fraction, "std"),
        "images_with_seg_masks": int(split_df["has_seg_mask"].sum()) if "has_seg_mask" in split_df else 0,
        "images_with_cht_masks": int(split_df["has_cht_mask"].sum()) if "has_cht_mask" in split_df else 0,
        "imaging_day_distribution": date_distribution,
        "imaging_time_distribution": imaging_time_distribution,        
        "treatment_distribution": treatment_distribution,
        "genotype_distribution": genotype_distribution,        
    }


def _value_count_string(series: pd.Series) -> str | None:
    clean = series.dropna()
    clean = clean[clean.astype(str).str.len() > 0]
    if clean.empty:
        return None
    counts = clean.astype(str).value_counts().sort_index()
    return "; ".join(f"{key}={int(value)}" for key, value in counts.items())


def _series_stat(series: pd.Series, stat: str) -> float:
    if series.empty:
        return np.nan
    return float(getattr(series, stat)())


def _safe_divide(numerator: Any, denominator: Any) -> float:
    if pd.isna(numerator) or pd.isna(denominator) or denominator == 0:
        return np.nan
    return float(numerator) / float(denominator)


def _nan_if_empty(values: np.ndarray, func: Any) -> float:
    if values.size == 0:
        return np.nan
    return float(func(values))


def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "dataset"


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if pd.isna(value):
        return None
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _reporting_recommendations(missing_splits: Sequence[str]) -> list[str]:
    recommendations = [
        "Report both on-disk split names and manuscript roles because ML literature uses test/validation terminology inconsistently.",
        "Report train, tuning/validation, and independent held-out test composition separately, including image counts and annotated HSPC instance counts.",
        "Report image acquisition or cohort balance variables available from filenames or metadata, such as imaging day and treatment, for every split.",
        "Report image dimensions and annotation burden summaries, including CHT mask area and HSPC cell-size mean/SD values, to document distribution shift and scale differences.",
    ]
    if missing_splits:
        recommendations.append(f"Missing expected split directories: {', '.join(missing_splits)}.")
    return recommendations
  
out_dir = "~/network/X/Labs/Blaser/staff/xavier/manuscripts/zf_im/figs/r_table/csvs"

# k_summary = characterize_dataset_directory(
#     "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/keyence/all_img_split",
#     dataset_name="Keyence",
#     treatment_source = "all_untreated",
#     treatment_patterns={
#         "dmso": r"dmso|vehicle",
#         "drug_a": r"drug[_-]?a",
#     },
#     date_regexes=(r"(?P<prefix>P\d+)[_-](?P<date>\d{8})",),
#     output_dir=out_dir,
# )
# 
# cs_summary = characterize_dataset_directory(
#     "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/all_img_split",
#     dataset_name="Chem Screen",
#     treatment_csv="/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/cs_drug_map.csv",
#     treatment_source="csv",
#     date_regexes=(r"(?P<prefix>P\d+)[_-](?P<date>\d{8})",),
#     output_dir=out_dir,
# )

uw_summary = characterize_dataset_directory(
    "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/uw_images_alt/all_img_split",
    dataset_name="CD41-GFP flk-mCherry",
    date_regexes=(
        r"(?<!\d)(?P<date>\d{1,2}[.]\d{1,2}[.]\d{2,4})(?!\d)",
    ),
    genotype_patterns={
        "adrb3a-hetxhom": r"(?:^|[_-])adrb3a[-_]?hetxhom(?:[_-]|$)",
        "WT": r"(?:^|[_-])WT(?:[_-]|$)",
    },
    default_genotype="unknown",
    output_dir=out_dir,
)
