from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Sequence, Tuple

import clip
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from a01_install_comp_ds import get_metrics_loader_for_lm

## defaults found online for normalizing images based on ImageNet
IMGNET_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
IMGNET_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

def _to_chw_float01(x: torch.Tensor) -> torch.Tensor:
    """Convert incoming raw tensor to CHW float32 in [0, 1]."""
    if x.ndim != 3:
        raise ValueError(f"Expected (C,H,W) tensor, got shape={tuple(x.shape)}")

    x = x.float()
    if x.max() > 1.0:
        x = x / 255.0

    c = x.shape[0]
    if c == 1:
        x = x.repeat(3, 1, 1)
    elif c == 2:
        x = torch.cat([torch.zeros_like(x[:1]), x], dim=0)
    elif c >= 4:
        x = x[:3]
    elif c != 3:
        raise ValueError(f"Unsupported channel count {c} for shape={tuple(x.shape)}")

    return x.clamp_(0.0, 1.0)


def _clip_preprocess_chw(batch_chw: torch.Tensor) -> torch.Tensor:
    """
    Normalize CHW images from a01 loader for CLIP.

    Input:  (B, C, H, W) in [0, 1]
    Output: (B, 3, 224, 224) normalized with CLIP mean/std.
    """
    if batch_chw.ndim != 4:
        raise ValueError(f"Expected (B,C,H,W), got shape={tuple(batch_chw.shape)}")

    batch_chw = F.interpolate(
        batch_chw,
        size=(224, 224),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )

    mean = IMGNET_MEAN.to(batch_chw.device, dtype=batch_chw.dtype)
    std = IMGNET_STD.to(batch_chw.device, dtype=batch_chw.dtype)
    return (batch_chw - mean) / std


@torch.no_grad()
def embed_loader(
    loader: torch.utils.data.DataLoader,
    model: torch.nn.Module,
    device: str,
) -> Tuple[pd.DataFrame, np.ndarray]:
    records = []
    vectors: List[np.ndarray] = []

    running_idx = 0
    for raw, _lab, ds_name in loader:
        if isinstance(ds_name, str):
            ds_names = [ds_name]
        else:
            ds_names = list(ds_name)

        chw_batch = torch.stack([_to_chw_float01(x) for x in raw], dim=0).to(device)
        clip_x = _clip_preprocess_chw(chw_batch)

        emb = model.encode_image(clip_x)
        emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-12)
        emb_np = emb.detach().cpu().numpy().astype(np.float32, copy=False)
        vectors.append(emb_np)

        for i, vec in enumerate(emb_np):
            rec = {
                "key": ds_names[i],
                "path": f"{ds_names[i]}::sample_{running_idx + i:08d}",
            }
            rec.update({f"e{j}": float(v) for j, v in enumerate(vec)})
            records.append(rec)

        running_idx += len(emb_np)

    emb_df = pd.DataFrame.from_records(records)
    if len(vectors) == 0:
        raise RuntimeError("No vectors were produced from loader.")

    X = np.concatenate(vectors, axis=0)
    return emb_df, X


def run_similarity(
    root: str,
    out_dir: str,
    split: str = "train",
    patch: int = 512,
    n_samples: int = 200,
    batch_size: int = 16,
    num_workers: int = 8,
    model_name: str = "ViT-B/32",
) -> Tuple[Path, Path]:
    """
    out_dir: directory to write embeddings.csv
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(model_name, device=device)  # CLIP (not open_clip)
    model.eval()

    loader = get_metrics_loader_for_lm(
        root=root,
        patch_shape=(patch, patch),
        split_choice=split,
        n_samples_per_dataset=n_samples,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    emb_df, X = embed_loader(loader=loader, model=model, device=device)

    out_path = Path(os.path.expanduser(out_dir))
    out_path.mkdir(parents=True, exist_ok=True)

    emb_csv = out_path / "embeddings.csv"
    emb_df.to_csv(emb_csv, index=False)

    labels = emb_df["path"]
    S = X @ X.T
    sim_csv = out_path / "embedding_cosine_matrix.csv"
    pd.DataFrame(S, index=labels, columns=labels).to_csv(sim_csv)

    print(f"Saved {len(emb_df)} embeddings -> {emb_csv}")
    print(f"Saved cosine similarity matrix -> {sim_csv}")
    return emb_csv, sim_csv

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="CLIP similarity over a01_install_comp_ds loader")
    ap.add_argument("--root", required=True, help="Root folder where torch-em datasets are stored/downloaded")
    ap.add_argument("--out_dir", required=True, help="Directory to write CSV outputs")
    ap.add_argument("--split", default="train", choices=["train"])
    ap.add_argument("--patch", default=512, type=int)
    ap.add_argument("--n_samples", default=200, type=int)
    ap.add_argument("--batch_size", default=16, type=int)
    ap.add_argument("--num_workers", default=8, type=int)
    ap.add_argument("--model_name", default="ViT-B/32")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    run_similarity(
        root=args.root,
        out_dir=args.out_dir,
        split=args.split,
        patch=args.patch,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        model_name=args.model_name,
    )
