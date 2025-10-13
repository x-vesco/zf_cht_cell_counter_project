import os
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import clip  # pip install git+https://github.com/openai/CLIP.git

def two_channel_to_rgb(arr2c):
    assert arr2c.ndim == 3 and arr2c.shape[-1] == 2, f"expected HxWx2, got {arr2c.shape}"
    C = arr2c[..., 0]
    N = arr2c[..., 1]
    R = np.zeros_like(C, dtype=np.uint8)
    rgb = np.stack([R, C, N], axis=-1)
    return Image.fromarray(rgb, mode="RGB")

def robust_open(path: str) -> Image.Image:
    """Open image; handle 16-bit/float via percentile stretch; return in-memory RGB image."""
    im = Image.open(path)                # no context manager; we'll detach below
    try:
        if im.mode in ("I;16", "I", "F"):
            arr = np.array(im, dtype=np.float32)
            lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
            if not np.isfinite(lo): lo = 0.0
            if not np.isfinite(hi) or hi <= lo:
                hi = max(float(np.nanmax(arr)) if np.isfinite(arr).any() else 1.0, lo + 1.0)
            arr = np.clip((arr - lo) / (hi - lo), 0, 1)
            im = Image.fromarray((arr * 255).astype(np.uint8))
        if im.mode != "RGB":
            im = im.convert("RGB")
        im.load()                        # read pixels into memory
        im_mem = im.copy()               # detach from file pointer
        return im_mem
    finally:
        try:
            im.close()
        except Exception:
            pass

@torch.no_grad()
def embed_batch(pil_list: List[Image.Image], model, preprocess, device) -> np.ndarray:
    xb = torch.stack([preprocess(im) for im in pil_list]).to(device)
    y = model.encode_image(xb)
    y = y / (y.norm(dim=-1, keepdim=True) + 1e-12)  # L2 normalization
    return y.detach().cpu().numpy()  # (B, D)

def dict_embeddings(
    dataset_dict: str,
    out_dir: str,
    csv_name: str =  "embeddings.csv",
    batch_size: int = 32,
    model_name: str = "ViT-B/32",
) -> Path:
    """
    dataset_dict: path to JSON mapping {key: [image_paths]}
                  (paths can be absolute or relative)
    out_dir: directory to write embeddings.csv
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(model_name, device=device)  # CLIP (not open_clip)
    model.eval()

    json_path = Path(os.path.expanduser(dataset_dict))
    with open(json_path, "r", encoding="utf-8") as f:
        index: Dict[str, List[str]] = json.load(f)

    records = []
    for key, paths in index.items():
        batch_imgs, batch_paths = [], []
        if key == "tissuenet": ## doesn't have saved imgs -- in .npz obj
            with np.load(os.path.expanduser(os.path.join(out_dir, key, 'test.npz'))) as data:
                X_train = data['X']
            n = len(X_train)
            pad = max(4, len(str(n - 1)))
            for i, x in enumerate(X_train):
                p = f"tissuenet_train_{i:0{pad}d}"
                try:
                    img = two_channel_to_rgb(x)
                except Exception as e:
                    print(f"[WARN] skip {p}: {e}")
                    continue
                batch_imgs.append(img); batch_paths.append(p)
        else:    
            for p in tqdm(paths, desc=f"Embedding {key}"):
                try:
                    img = robust_open(p)
                except Exception as e:
                    print(f"[WARN] skip {p}: {e}")
                    continue
                batch_imgs.append(img); batch_paths.append(p)

            if len(batch_imgs) == batch_size:
                vecs = embed_batch(batch_imgs, model, preprocess, device)
                for bp, v in zip(batch_paths, vecs):
                    rec = {"key": key, "path": bp}
                    rec.update({f"e{i}": float(x) for i, x in enumerate(v)})
                    records.append(rec)
                batch_imgs.clear(); batch_paths.clear()

        if batch_imgs:
            vecs = embed_batch(batch_imgs, model, preprocess, device)
            for bp, v in zip(batch_paths, vecs):
                rec = {"key": key, "path": bp}
                rec.update({f"e{i}": float(x) for i, x in enumerate(v)})
                records.append(rec)

    out_dir = Path(os.path.expanduser(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / csv_name
    pd.DataFrame.from_records(records).to_csv(out_csv, index=False)
    print(f"\nSaved {len(records)} embeddings → {out_csv}")
    return out_csv

# ---- run ----
dataset_dict = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/dataset_files_index.json"
out_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision"

dict_embeddings(
    dataset_dict=dataset_dict,
    out_dir=out_dir,
    batch_size=32,
    model_name="ViT-B/32")  #or"ViT-B/16"

blaser_dict = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/blaser_lab_files_index.json"    
dict_embeddings(
    dataset_dict=blaser_dict,
    out_dir=out_dir,
    csv_name = "blaser_lab_embeddings.csv",
    batch_size=32,
    model_name="ViT-B/32")  #or"ViT-B/16"
    
dataset_path = os.path.join(out_dir, "embeddings.csv")
blaser_path = os.path.join(out_dir, "blaser_lab_embeddings.csv")

embeddings_df = pd.read_csv(dataset_path)
blaser_df = pd.read_csv(blaser_path)
all_emb_df = pd.concat([embeddings_df, blaser_df], ignore_index=True)

meta_data = all_emb_df[["key", "path"]].copy()
labels = meta_data["path"]

## saving as numpy array with just the embeddings (e[0:511])
X = all_emb_df[[c for c in all_emb_df.columns if c.startswith("e")]].to_numpy(dtype=np.float32)

# cosine matrix
S = X @ X.T ## dot product with transformed embeddings (already L2 normalized)

# dataframe
S_df = pd.DataFrame(S, index=labels, columns=labels)

# save with row/col names
S_df.to_csv(os.path.join(out_dir,"embedding_cosine_matrix.csv"))  
    
