import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import defaultdict
import os
import sys 

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
sys.path.insert(0, src_path)

from zf_cht_cell_counter.a02_dataset_transformations import TailDataset

root_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/approved_approach/patches")

train_dataset = TailDataset(
    root_path=root_dir,
    aug_type="original",
    dataset_type="train",
    mask_type = "hspc",
    train_transform=True,  # Use training transformations
    train_aug_multiply=1,   # Multiply dataset size with augmentations
    rgb_to_grey="pick_red",
    nd2_chan=None,
    nd2_rgb_index=None
    )

import numpy as np
import torch
from collections import defaultdict

# ---- metrics ----
def img_stats(img, eps=1e-6):
    if img.ndim == 3:
        img = img[0]
    v = img.flatten().float()
    p01 = torch.quantile(v, 0.01)
    p10 = torch.quantile(v, 0.10)
    p50 = torch.quantile(v, 0.50)
    p90 = torch.quantile(v, 0.90)
    p99 = torch.quantile(v, 0.99)
    dyn = p99 - p01
    snr = (p99 - p50) / (p50 - p10 + eps)
    return {
        "p01": float(p01), "p10": float(p10), "p50": float(p50),
        "p90": float(p90), "p99": float(p99),
        "dyn_range": float(dyn),
        "snr_proxy": float(snr),
    }

def foreground_fraction(img, k=1.5):
    if img.ndim == 3:
        img = img[0]
    v = img.flatten().float()
    p50 = torch.quantile(v, 0.50)
    p90 = torch.quantile(v, 0.90)
    thr = p50 + k * (p90 - p50)
    return float((img > thr).float().mean())

def cell_metrics(img, seg):
    if img.ndim == 3:
        img = img[0]
    seg_t = seg if torch.is_tensor(seg) else torch.as_tensor(seg)
    if seg_t.ndim == 3 and seg_t.shape[0] == 1:
        seg_t = seg_t[0]

    fg = seg_t > 0
    n_cells = int(seg_t.max().item())
    area = float(fg.float().mean().item())

    if fg.any():
        inside = img[fg].float().mean()
        outside = img[~fg].float().mean()
        contrast = float((inside - outside).item())
        ratio = float((inside / (outside + 1e-6)).item())
    else:
        contrast = 0.0
        ratio = 1.0

    return {"n_cells": n_cells, "cell_area_frac": area, "cell_bg_contrast": contrast, "cell_bg_ratio": ratio}

def mean_abs_diff(a, b):
    return float((a - b).abs().mean().item())

# ---- dataset audit (numeric only) ----
def audit_hspc_dataset_numeric(ds, max_items=2000):
    metrics = defaultdict(list)
    n = min(len(ds), max_items)
    print(f"Auditing {n} samples...")

    for i in range(n):
        img, seg, *_ = ds[i]
        img = img.detach().cpu() if torch.is_tensor(img) else torch.as_tensor(img)
        seg = seg.detach().cpu() if torch.is_tensor(seg) else torch.as_tensor(seg)

        for k, v in img_stats(img).items():
            metrics[k].append(v)

        metrics["fg_frac_k1.5"].append(foreground_fraction(img, k=1.5))

        cm = cell_metrics(img[0] if img.ndim == 3 else img, seg)
        for k, v in cm.items():
            metrics[k].append(v)

        metrics["is_empty_seg"].append(1 if cm["n_cells"] == 0 else 0)

    metrics_np = {k: np.array(v) for k, v in metrics.items()}

    def summarize(name):
        x = metrics_np[name]
        return f"{name:>16}: mean={x.mean():.4g}  p10={np.percentile(x,10):.4g}  p50={np.percentile(x,50):.4g}  p90={np.percentile(x,90):.4g}"

    print("\n--- Summary ---")
    for k in ["n_cells", "cell_area_frac", "cell_bg_contrast", "cell_bg_ratio", "dyn_range", "snr_proxy", "fg_frac_k1.5"]:
        if k in metrics_np:
            print(summarize(k))
    print(f"{'empty seg %':>16}: {100*metrics_np['is_empty_seg'].mean():.2f}%")

    return metrics_np

# ---- augmentation strength vs baseline (numeric only) ----
def audit_aug_strength_vs_baseline(train_ds, plain_ds, base_index=0, repeats=80):
    base_img, base_seg, *_ = plain_ds[base_index]
    base_img = base_img.detach().cpu()
    base_seg = base_seg.detach().cpu()

    base_fg = foreground_fraction(base_img)
    base_cm = cell_metrics(base_img[0] if base_img.ndim == 3 else base_img, base_seg)

    diffs = []
    fg_d  = []
    contrast_d = []
    ratio_d = []

    for _ in range(repeats):
        imgA, segA, *_ = train_ds[base_index]
        imgA = imgA.detach().cpu()
        segA = segA.detach().cpu()

        diffs.append(mean_abs_diff(base_img, imgA))
        fg_d.append(abs(base_fg - foreground_fraction(imgA)))

        cmA = cell_metrics(imgA[0] if imgA.ndim == 3 else imgA, segA)
        contrast_d.append(abs(base_cm["cell_bg_contrast"] - cmA["cell_bg_contrast"]))
        ratio_d.append(abs(base_cm["cell_bg_ratio"] - cmA["cell_bg_ratio"]))

    diffs = np.array(diffs)
    fg_d = np.array(fg_d)
    contrast_d = np.array(contrast_d)
    ratio_d = np.array(ratio_d)

    print("\n--- Augmentation strength vs NON-augmented baseline ---")
    print(f"mean abs diff:   mean={diffs.mean():.4g}  p50={np.percentile(diffs,50):.4g}  p90={np.percentile(diffs,90):.4g}")
    print(f"fg frac |Δ|:     mean={fg_d.mean():.4g}   p50={np.percentile(fg_d,50):.4g}   p90={np.percentile(fg_d,90):.4g}")
    print(f"contrast |Δ|:    mean={contrast_d.mean():.4g} p50={np.percentile(contrast_d,50):.4g} p90={np.percentile(contrast_d,90):.4g}")
    print(f"cell/bg ratio|Δ| mean={ratio_d.mean():.4g} p50={np.percentile(ratio_d,50):.4g} p90={np.percentile(ratio_d,90):.4g}")

    return {"mean_abs_diff": diffs, "fg_delta": fg_d, "contrast_delta": contrast_d, "ratio_delta": ratio_d}

plain_dataset = TailDataset(
    root_path=root_dir,
    aug_type="original",
    dataset_type="validation",   # <- deterministic path in your code
    mask_type="hspc",
    train_transform=True,
    train_aug_multiply=1,
    rgb_to_grey="pick_red",
    nd2_chan=None,
    nd2_rgb_index=None
)

audit_hspc_dataset_numeric(plain_dataset, max_items=2000)
audit_aug_strength_vs_baseline(train_dataset, plain_dataset, base_index=0, repeats=80)



# ---------- metrics ----------
def img_stats(img, eps=1e-6):
    # img: torch tensor CxHxW or HxW, float (any range)
    if img.ndim == 3:
        img = img[0]
    v = img.flatten().float()
    p01 = torch.quantile(v, 0.01)
    p10 = torch.quantile(v, 0.10)
    p50 = torch.quantile(v, 0.50)
    p90 = torch.quantile(v, 0.90)
    p99 = torch.quantile(v, 0.99)
    dyn = p99 - p01
    snr = (p99 - p50) / (p50 - p10 + eps)
    return {
        "p01": float(p01), "p10": float(p10), "p50": float(p50),
        "p90": float(p90), "p99": float(p99),
        "dyn_range": float(dyn),
        "snr_proxy": float(snr),
    }

def foreground_fraction(img, k=1.5):
    # robust, scale-free foreground heuristic
    if img.ndim == 3:
        img = img[0]
    v = img.flatten().float()
    p50 = torch.quantile(v, 0.50)
    p90 = torch.quantile(v, 0.90)
    thr = p50 + k * (p90 - p50)
    return float((img > thr).float().mean())

def cell_metrics(img, seg):
    # img: CxHxW or HxW float; seg: HxW int labels (0 background)
    if img.ndim == 3:
        img = img[0]
    if torch.is_tensor(seg):
        seg_t = seg
    else:
        seg_t = torch.as_tensor(seg)

    fg = seg_t > 0
    n_cells = int(seg_t.max().item())  # assumes relabeled sequentially, which you do
    area = float(fg.float().mean().item())

    if fg.any():
        inside = img[fg].float().mean()
        outside = img[~fg].float().mean()
        contrast = float((inside - outside).item())
        ratio = float((inside / (outside + 1e-6)).item())
    else:
        contrast = 0.0
        ratio = 1.0

    return {"n_cells": n_cells, "cell_area_frac": area, "cell_bg_contrast": contrast, "cell_bg_ratio": ratio}

def corr_distance(a, b, eps=1e-6):
    # 0 = identical up to affine intensity scaling; higher = more structural difference
    if a.ndim == 3: a = a[0]
    if b.ndim == 3: b = b[0]
    a = a.float(); b = b.float()
    a = (a - a.mean()) / (a.std() + eps)
    b = (b - b.mean()) / (b.std() + eps)
    corr = (a.flatten() * b.flatten()).mean()
    return float(1.0 - corr.item())

# ---------- run audit ----------
def audit_hspc_dataset(ds, max_items=None, device="cpu"):
    """
    ds: your TailDataset (mask_type='hspc', dataset_type='train' usually)
    max_items: limit samples for speed (e.g. 2000). None = all.
    """
    metrics = defaultdict(list)

    n = len(ds) if max_items is None else min(len(ds), max_items)
    print(f"Auditing {n} samples...")

    for i in range(n):
        out = ds[i]
        # Your TailDataset returns: image, mask, img_path, padding_values, wh_og_dim, cht_binary, wgt_patch
        img, seg, img_path, *_ = out

        # ensure tensors on CPU for quantiles
        if torch.is_tensor(img):
            img_t = img.detach().cpu()
        else:
            img_t = torch.as_tensor(img)

        if torch.is_tensor(seg):
            seg_t = seg.detach().cpu()
        else:
            seg_t = torch.as_tensor(seg)

        # seg may be 1xHxW depending on your pipeline; make it HxW
        if seg_t.ndim == 3 and seg_t.shape[0] == 1:
            seg_t = seg_t[0]

        # basic image stats
        s = img_stats(img_t)
        for k, v in s.items():
            metrics[k].append(v)

        # heuristics about signal
        metrics["fg_frac_k1.5"].append(foreground_fraction(img_t, k=1.5))

        # instance mask-driven
        cm = cell_metrics(img_t, seg_t)
        for k, v in cm.items():
            metrics[k].append(v)

        # a quick check for empties
        metrics["is_empty_seg"].append(1 if int(seg_t.max().item()) == 0 else 0)

    # convert to numpy
    metrics_np = {k: np.array(v) for k, v in metrics.items()}

    # summary prints
    def summarize(name):
        x = metrics_np[name]
        return f"{name:>16}: mean={x.mean():.4g}  p10={np.percentile(x,10):.4g}  p50={np.percentile(x,50):.4g}  p90={np.percentile(x,90):.4g}"

    print("\n--- Summary ---")
    for k in ["n_cells", "cell_area_frac", "cell_bg_contrast", "cell_bg_ratio", "dyn_range", "snr_proxy", "fg_frac_k1.5"]:
        if k in metrics_np:
            print(summarize(k))
    print(f"{'empty seg %':>16}: {100*metrics_np['is_empty_seg'].mean():.2f}%")

    # histograms
    def hist_plot(key, bins=50):
        x = metrics_np[key]
        plt.figure()
        plt.hist(x, bins=bins)
        plt.title(key)
        plt.xlabel(key)
        plt.ylabel("count")
        plt.show()

    for key in ["n_cells", "cell_area_frac", "cell_bg_contrast", "cell_bg_ratio", "dyn_range", "snr_proxy", "fg_frac_k1.5"]:
        if key in metrics_np:
            hist_plot(key)

    return metrics_np

# ---------- augmentation strength test ----------
def audit_augmentation_strength(ds, base_index=0, repeats=50):
    """
    Calls ds[base_index] repeatedly and measures how much the returned image varies.
    Works only if ds is stochastic (your train dataset is).
    """
    imgs = []
    for _ in range(repeats):
        img, seg, *_ = ds[base_index]
        imgs.append(img.detach().cpu())

    ref = imgs[0]
    corr_d = []
    l1_d = []
    fg_d = []

    for j in range(1, repeats):
        a = ref
        b = imgs[j]
        corr_d.append(corr_distance(a, b))
        l1_d.append(float((a - b).abs().mean().item()))
        fg_d.append(abs(foreground_fraction(a) - foreground_fraction(b)))

    print("\n--- Augmentation strength (vs first draw) ---")
    print(f"corr_distance: mean={np.mean(corr_d):.4g}  p90={np.percentile(corr_d,90):.4g}")
    print(f"mean abs diff: mean={np.mean(l1_d):.4g}  p90={np.percentile(l1_d,90):.4g}")
    print(f"fg frac |Δ|  : mean={np.mean(fg_d):.4g}  p90={np.percentile(fg_d,90):.4g}")

    plt.figure(); plt.hist(corr_d, bins=30); plt.title("corr_distance"); plt.show()
    plt.figure(); plt.hist(l1_d, bins=30); plt.title("mean abs diff"); plt.show()
    plt.figure(); plt.hist(fg_d, bins=30); plt.title("foreground fraction |Δ|"); plt.show()
    
metrics = audit_hspc_dataset(train_dataset, max_items=2000)  # start with 2k for speed
audit_augmentation_strength(train_dataset, base_index=0, repeats=80)
    
