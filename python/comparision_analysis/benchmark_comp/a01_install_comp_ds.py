from __future__ import annotations

## yet.Please download the dataset from https://datasets.deepcell.org/data and put it here: /home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/torchem_dataset_download/tissuenet/tissuenet_v1.1.zip
### implemented from micro-sam directory
###  https://github.com/computational-cell-analytics/micro-sam/blob/393a05b3487bac641fc873fc8cd715ac9385c1e7/finetuning/generalists/training/light_microscopy/obtain_lm_datasets.py#L18
## CHATGPT helped me rewrite to create _safe loading fxn

#!/usr/bin/env python3
"""
Unbiased dataset patch loader + robust "try/catch" registry (micro-SAM-style).

Goal:
  - "Load each dataset" in a micro-SAM-like list (same sources),
  - BUT sample  512x512 patches (no MinInstanceSampler, no distance targets)
  - Computes with n_samples per dataset
  - AND gracefully skip datasets that fail (print why).

This script:
  1) Tries to instantiate each torch-em LM dataset with patch sampling (requires patch_shape).
  2) Wraps each dataset with a name so downstream metric code can aggregate by dataset.
  3) Prints [OK]/[SKIP] like micro-SAM.
"""

import os
import traceback
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch_em
from torch_em.data import datasets
from torch_em.data import ConcatDataset
from torch_em.data.datasets.light_microscopy.neurips_cell_seg import to_rgb
from torch_em.transform.raw import normalize


# -----------------------------------------------------------------------------
# Raw transforms (borrowed from micro-SAM generalist LM setup)
# -----------------------------------------------------------------------------
def _to_8bit(raw: np.ndarray) -> np.ndarray:
    """Ensure 3 channels + normalize to uint8 [0..255]."""
    if raw.ndim == 3 and raw.shape[0] == 1:
        raw = np.concatenate([raw] * 3, axis=0)
    raw = to_rgb(raw)
    raw = (normalize(raw) * 255).astype(np.uint8)
    return raw


def _identity(raw: np.ndarray) -> np.ndarray:
    """Ensure 3 channels, do not rescale."""
    return to_rgb(raw)


def _cellpose_raw_trafo(x: np.ndarray) -> np.ndarray:
    """Cellpose 'cyto' channel logic from micro-SAM."""
    r, g, b = x
    assert g.max() != 0

    if r.max() == 0:
        assert b.max() == 0
        x = np.concatenate([g[None]] * 3, axis=0)
    elif r.max() != 0 and g.max() != 0:
        x = np.stack([g, r, np.zeros_like(b)], axis=0)

    return to_rgb(x)


# -----------------------------------------------------------------------------
# Dataset wrapper to preserve name when using ConcatDataset
# -----------------------------------------------------------------------------
class NamedDataset(torch.utils.data.Dataset):
    """
    Wrap a torch-em dataset so we can carry a dataset name through __getitem__.

    torch_em.data.ConcatDataset expects dataset objects to expose attributes
    like .ndim, .patch_shape, etc. We proxy unknown attributes to the wrapped dataset.
    """
    def __init__(self, ds: torch.utils.data.Dataset, name: str):
        self.ds = ds
        self.name = name

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        out = self.ds[idx]
        raw, lab = out[0], out[1]
        return raw, lab, self.name

    def __getattr__(self, attr):
        return getattr(self.ds, attr)

# -----------------------------------------------------------------------------
# Robust "try dataset" helper (prints micro-SAM-style OK/SKIP)
# -----------------------------------------------------------------------------
def _try_add(datasets_out: List[torch.utils.data.Dataset], label: str, fn: Callable[[], torch.utils.data.Dataset]):
    try:
        ds = fn()
        datasets_out.append(ds)
        print(f"[OK] {label}")
    except Exception as e:
        print(f"[SKIP] {label}: {e}")

# -----------------------------------------------------------------------------
# MAIN: build per-dataset loaders (unbiased patches, capped n_samples)
# -----------------------------------------------------------------------------
def get_lm_datasets_unbiased_like_microsam(
    root: str,
    patch_shape: Tuple[int, int] = (512, 512),
    split_choice: str = "train",            # "train" or "val"
    n_samples_per_dataset: int = 200,       # compute cap PER dataset entry
    label_dtype: torch.dtype = torch.int32, # keep instance-id masks
) -> List[torch.utils.data.Dataset]:
    """
    Create a list of torch-em datasets similar to micro-SAM's LM list, but:
      - no MinInstanceSampler (unbiased patch sampling)
      - no PerObjectDistanceTransform (keep instance ids)
      - cap compute with n_samples_per_dataset

    Returns: list of NamedDataset-wrapped datasets.
    """
    assert split_choice in ("train", "val")

    out: List[torch.utils.data.Dataset] = []

    # -------------------------
    # LIVECell: one dataset per cell type
    # -------------------------
    def add_livecell():
        for ctype in datasets.livecell.CELL_TYPES:
            _try_add(
                out,
                f"LIVECell ({ctype})",
                lambda ctype=ctype: NamedDataset(
                    datasets.get_livecell_dataset(
                        path=os.path.join(root, "livecell"),
                        split=split_choice,
                        patch_shape=patch_shape,
                        download=True,
                        cell_types=[ctype],
                        raw_transform=_identity,
                        label_transform=None,
                        label_dtype=label_dtype,
                        n_samples=n_samples_per_dataset,
                        sampler=None,  # unbiased
                    ),
                    name=f"livecell:{ctype}",
                ),
            )

    # -------------------------
    # EmbedSeg (four named subsets)
    # -------------------------
    def add_embedseg():
        names = [
            "Mouse-Organoid-Cells-CBG",
            "Mouse-Skull-Nuclei-CBG",
            "Platynereis-ISH-Nuclei-CBG",
            "Platynereis-Nuclei-CBG",
        ]
        for name in names:
            _try_add(
                out,
                f"EmbedSeg ({name})",
                lambda name=name: NamedDataset(
                    datasets.get_embedseg_dataset(
                        path=os.path.join(root, "embedseg"),
                        name=name,
                        patch_shape=(1, *patch_shape),
                        download=True,
                        ndim=2,
                        raw_transform=_to_8bit,
                        label_transform=None,
                        label_dtype=label_dtype,
                        n_samples=n_samples_per_dataset,
                        sampler=None,  # unbiased
                    ),
                    name=f"embedseg:{name}",
                ),
            )

    # -------------------------
    # YeaZ (bf/phc)
    # -------------------------
    def add_yeaz():
        for choice in ("bf", "phc"):
            _try_add(
                out,
                f"YeaZ ({choice})",
                lambda choice=choice: NamedDataset(
                    datasets.get_yeaz_dataset(
                        path=os.path.join(root, "yeaz"),
                        patch_shape=patch_shape,
                        download=True,
                        ndim=2,
                        split=split_choice,
                        choice=choice,
                        raw_transform=_to_8bit,
                        label_transform=None,
                        label_dtype=label_dtype,
                        sampler=None,  # unbiased
                    ),
                    name=f"yeaz:{choice}",
                ),
            )

    # -------------------------
    # CTC: many datasets (micro-SAM only uses for train, we'll keep same)
    # -------------------------
    def add_ctc():
        if split_choice != "train":
            return
        _try_add(
            out,
            "CTC (base folder)",
            lambda: NamedDataset(
                datasets.get_ctc_segmentation_dataset(
                    path=os.path.join(root, "ctc"),
                    dataset_name=list(datasets.ctc.CTC_CHECKSUMS["train"].keys())[0],
                    patch_shape=(1, *patch_shape),
                    download=True,
                    raw_transform=_to_8bit,
                    label_transform=None,
                    label_dtype=label_dtype,
                    sampler=None,  # unbiased
                ),
                name=f"ctc:base",
            ),
        )
        for ds_name in datasets.ctc.CTC_CHECKSUMS["train"].keys():
            if ds_name in ("Fluo-N2DH-GOWT1", "Fluo-N2DL-HeLa"):
                continue
            _try_add(
                out,
                f"CTC ({ds_name})",
                lambda ds_name=ds_name: NamedDataset(
                    datasets.get_ctc_segmentation_dataset(
                        path=os.path.join(root, "ctc"),
                        dataset_name=ds_name,
                        patch_shape=(1, *patch_shape),
                        download=True,
                        raw_transform=_to_8bit,
                        label_transform=None,
                        label_dtype=label_dtype,
                        sampler=None,  # unbiased
                    ),
                    name=f"ctc:{ds_name}",
                ),
            )

    # -------------------------
    # Single-entry datasets (micro-SAM list)
    # -------------------------
    _try_add(
        out,
        "TissueNet",
        lambda: NamedDataset(
            datasets.get_tissuenet_dataset(
                path=os.path.join(root, "tissuenet"),
                split=split_choice,
                patch_shape=patch_shape,
                download=True,
                raw_channel="rgb",
                label_channel="cell",
                raw_transform=_to_8bit,       # keep it simple; micro-SAM uses ResizeRawTrafo
                label_transform=None,         # keep instance labels if available
                label_dtype=label_dtype,
                n_samples=n_samples_per_dataset,
                sampler=None,                 # unbiased
            ),
            name=f"tissuenet",
        ),
    )

    _try_add(
        out,
        "DeepBacs",
        lambda: NamedDataset(
            datasets.get_deepbacs_dataset(
                path=os.path.join(root, "deepbacs"),
                split=split_choice,
                patch_shape=patch_shape,
                download=True,
                raw_transform=_to_8bit,
                label_transform=None,
                label_dtype=label_dtype,
                n_samples=n_samples_per_dataset,
                sampler=None,  # unbiased
            ),
            name=f"deepbacs",
        ),
    )

    _try_add(
        out,
        "PlantSeg (root)",
        lambda: NamedDataset(
            datasets.get_plantseg_dataset(
                path=os.path.join(root, "plantseg"),
                name="root",
                split=split_choice,
                patch_shape=(1, *patch_shape),
                download=True,
                ndim=2,
                raw_transform=_to_8bit,
                label_transform=None,
                label_dtype=label_dtype,
                n_samples=n_samples_per_dataset,
                sampler=None,  # unbiased
            ),
            name=f"plantseg:root",
        ),
    )

    _try_add(
        out,
        "NeurIPS CellSeg (supervised)",
        lambda: NamedDataset(
            datasets.get_neurips_cellseg_supervised_dataset(
                root=os.path.join(root, "neurips_cellseg"),
                split=split_choice,
                patch_shape=patch_shape,
                download=True,
                raw_transform=_to_8bit,
                label_transform=None,
                label_dtype=label_dtype,
                n_samples=n_samples_per_dataset,
                sampler=None,  # unbiased
            ),
            name=f"neurips_cellseg_supervised",
        ),
    )

    _try_add(
        out,
        "DSB",
        lambda: NamedDataset(
            datasets.get_dsb_dataset(
                path=os.path.join(root, "dsb"),
                split=split_choice if split_choice == "train" else "test",
                patch_shape=patch_shape,
                download=True,
                raw_transform=_identity,
                label_transform=None,
                label_dtype=label_dtype,
                n_samples=n_samples_per_dataset,
                sampler=None,  # unbiased
            ),
            name=f"dsb",
        ),
    )

    _try_add(
        out,
        "DynamicNuclearNet",
        lambda: NamedDataset(
            datasets.get_dynamicnuclearnet_dataset(
                path=os.path.join(root, "dynamicnuclearnet"),
                split=split_choice,
                patch_shape=patch_shape,
                download=True,
                raw_transform=_to_8bit,
                label_transform=None,
                label_dtype=label_dtype,
                n_samples=n_samples_per_dataset,
                sampler=None,  # unbiased
            ),
            name=f"dynamicnuclearnet",
        ),
    )

    _try_add(
        out,
        "Cellpose (cyto)",
        lambda: NamedDataset(
            datasets.get_cellpose_dataset(
                path=os.path.join(root, "cellpose"),
                choice="cyto",
                split=split_choice if split_choice == "train" else "test",
                patch_shape=patch_shape,
                download=True,
                raw_transform=_cellpose_raw_trafo,
                label_transform=None,
                label_dtype=label_dtype,
                n_samples=n_samples_per_dataset,
                sampler=None,  # unbiased
            ),
            name=f"cellpose:cyto",
        ),
    )

    _try_add(
        out,
        "Omnipose",
        lambda: NamedDataset(
            datasets.get_omnipose_dataset(
                path=os.path.join(root, "omnipose"),
                split=split_choice if split_choice == "train" else "test",
                patch_shape=patch_shape,
                download=True,
                raw_transform=_to_8bit,
                label_transform=None,
                label_dtype=label_dtype,
                n_samples=n_samples_per_dataset,
                sampler=None,  # unbiased
            ),
            name=f"omnipose",
        ),
    )

    _try_add(
        out,
        "Orgasegment",
        lambda: NamedDataset(
            datasets.get_orgasegment_dataset(
                path=os.path.join(root, "orgasegment"),
                split=split_choice,
                patch_shape=patch_shape,
                download=True,
                raw_transform=_identity,
                label_transform=None,
                label_dtype=label_dtype,
                n_samples=n_samples_per_dataset,
                sampler=None,  # unbiased
            ),
            name=f"orgasegment",
        ),
    )

    # add multi-entry groups
    add_livecell()
    add_embedseg()
    add_yeaz()
    add_ctc()

    return out


def get_metrics_loader_for_lm(
    root: str,
    patch_shape: Tuple[int, int] = (512, 512),
    split_choice: str = "train",
    n_samples_per_dataset: int = 200,
    batch_size: int = 1,
    num_workers: int = 8,
) -> torch.utils.data.DataLoader:
    datasets_list = get_lm_datasets_unbiased_like_microsam(
        root=root,
        patch_shape=patch_shape,
        split_choice=split_choice,
        n_samples_per_dataset=n_samples_per_dataset,
        label_dtype=torch.int32,
    )

    if len(datasets_list) == 0:
        raise RuntimeError("No datasets could be constructed; check [SKIP] logs above.")

    concat = ConcatDataset(*datasets_list)

    # NOTE: shuffle=False keeps deterministic-ish behavior since each ds typically uses idx-based RNG internally
    loader = torch_em.get_data_loader(concat, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return loader


# -----------------------------------------------------------------------------
# Example usage (in your metric script)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root folder where torch-em datasets are stored/downloaded.")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--patch", default=512, type=int)
    ap.add_argument("--n_samples", default=200, type=int, help="Cap per dataset entry.")
    ap.add_argument("--workers", default=8, type=int)
    args = ap.parse_args()
