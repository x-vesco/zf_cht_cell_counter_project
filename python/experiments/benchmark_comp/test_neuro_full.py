import os
import traceback
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch_em
from torch_em import default_segmentation_dataset
from torch_em.data import datasets
from torch_em.data import ConcatDataset, MinInstanceSampler
from torch_em.data.datasets.light_microscopy.neurips_cell_seg import to_rgb
from torch_em.transform.raw import normalize
from pathlib import Path

import benchmark_utils as butils

CHOSEN_SAMPLER = MinInstanceSampler()

root = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/torchem_dataset_download")

try:
    ds=datasets.get_neurips_cellseg_supervised_dataset(
                root=os.path.join(root, "neurips_cellseg"),
                split="train",
                patch_shape=(512, 512),
                download=True,
                raw_transform=butils._to_8bit,
                label_transform=butils._ensure_writable_label,
                label_dtype=torch.int32,
                n_samples=200,
                sampler=CHOSEN_SAMPLER,  # unbiased
            )
    print("OK len:", len(ds))
except Exception as e:
    import traceback
    print("ERROR repr:", repr(e))
    traceback.print_exc()

