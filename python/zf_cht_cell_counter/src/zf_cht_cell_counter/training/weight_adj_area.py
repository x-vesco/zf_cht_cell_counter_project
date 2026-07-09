import os
from math import sqrt
from pathlib import Path
from typing import Optional, Union, Sequence

import numpy as np
import torch
from PIL import Image
import cv2

## better way to load segmentation masks
from zf_cht_cell_counter.utils.image_io import _load_seg_mask

def compute_pos_weight(
    loader=None,
    dir: Optional[str] = None,
    mask_type: str = "hspc",
    mask_suffix: str = "_seg.npy",
    weight_mode: str = "sqrt_ratio",
    threshold: int = 124,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Compute positive class weight from either a dataloader or a directory.

    weight_mode:
      - "sqrt_ratio"          -> sqrt(neg / pos)
      - "three_quarter_ratio" -> (neg / pos) ** 0.75
      - "raw_ratio"           -> neg / pos
    """
    if (loader is None) == (dir is None):
        raise ValueError("Provide exactly one of `loader` or `dir`.")

    pos, neg = 0, 0

    if loader is not None:
        for batch in loader:
            img, mask, image_path, padding, wh_og_dim, cht_binary, wgt_map = batch

            m = (mask > 0).to(torch.long)
            if m.ndim == 4 and m.shape[1] == 1:
                m = m[:, 0]

            batch_pos = int(m.sum().item())
            batch_neg = int(m.numel() - batch_pos)

            pos += batch_pos
            neg += batch_neg

    else:
        dir = Path(os.path.expanduser(str(dir)))
        if not dir.is_dir():
            raise FileNotFoundError(f"Directory not found: {dir}")

        for p in dir.iterdir():
            if not p.name.endswith(mask_suffix):
                continue

            if mask_type == "tail":
                mask = np.array(Image.open(p).convert("L"))
                binary = (mask > threshold).astype(np.uint8)
                pos_pixels = int(binary.sum())
                neg_pixels = int(binary.size - pos_pixels)

            elif mask_type == "hspc":
                arr = np.load(p, allow_pickle=True)
                if isinstance(arr, np.ndarray) and arr.dtype == object and arr.size == 1:
                    arr = arr.item()
                if isinstance(arr, dict):
                    arr = arr["masks"]
                binary = (arr > 0).astype(np.uint8)
                pos_pixels = int(binary.sum())
                cht_path = Path(str(p).replace("_seg.npy", "_mask.png"))
                if cht_path.exists():
                    cht = (np.array(Image.open(cht_path).convert("L")) > 0).astype(np.uint8)
                    neg_pixels = max(int(cht.sum()) - pos_pixels, 0)
                else:
                    neg_pixels = int(binary.size - pos_pixels)

            else:
                raise ValueError(f"mask_type must be 'tail' or 'hspc', got {mask_type!r}")

            pos += pos_pixels
            neg += neg_pixels

    if pos <= 0:
        pos_weight = 1.0
        msg = "No positive pixels found; using pos_weight=1.0"
    else:
        ratio = neg / (pos + 1e-12)

        if weight_mode == "sqrt_ratio":
            pos_weight = sqrt(ratio)
        elif weight_mode == "three_quarter_ratio":
            pos_weight = ratio ** 0.75
        elif weight_mode == "raw_ratio":
            pos_weight = ratio
        else:
            raise ValueError(
                f"Unsupported weight_mode={weight_mode!r}. "
                "Use 'sqrt_ratio', 'three_quarter_ratio', or 'raw_ratio'."
            )

        msg = f"Using {weight_mode}: {pos_weight}"

    print(f"{msg} (pos={pos}, neg={neg})")
    return torch.tensor([pos_weight], dtype=torch.float32, device=device)

def instance_areas(seg: np.ndarray) -> np.ndarray:
    seg = np.asarray(seg).squeeze()

    if seg.ndim != 2 or seg.size == 0:
        return np.array([], dtype=np.int64)

    if np.issubdtype(seg.dtype, np.integer):
        max_label = int(seg.max(initial=0))

        # Fast path for normal instance labels.
        if max_label <= 100_000:
            counts = np.bincount(seg.ravel().astype(np.int64, copy=False))
            areas = counts[1:]  # skip background label 0
            return areas[areas > 0]

    # Safe fallback for sparse/high-valued labels.
    labels, counts = np.unique(seg, return_counts=True)
    return counts[labels != 0]


def label_values(seg: np.ndarray) -> np.ndarray:
    labels = np.unique(seg)
    return labels[labels != 0]


def cv2_max_feret_diameter(mask: np.ndarray) -> float:
    mask_u8 = (mask > 0).astype(np.uint8)

    contours, _ = cv2.findContours(
        mask_u8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        return 0.0

    pts = np.concatenate(contours, axis=0).reshape(-1, 2).astype(np.float32)

    if pts.shape[0] < 2:
        return 0.0

    hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float32)

    if hull.shape[0] < 2:
        return 0.0

    # Pairwise max distance. Cells are small, so this is acceptable.
    diff = hull[:, None, :] - hull[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    return float(np.sqrt(np.max(d2)))


def moment_minor_axis_length(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask > 0)

    if xs.size < 2:
        return 0.0

    coords = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    coords -= coords.mean(axis=0, keepdims=True)
    cov = np.cov(coords, rowvar=False, bias=True)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    minor_var = float(np.min(eigvals))

    # Regionprops-style ellipse axis length approximation.
    return float(4.0 * np.sqrt(minor_var))

def calc_average_cell_diameter_cv2(dir, cell_ext="_seg.npy"):
    sd_max_feret = stdev(all_max_feret_diams) if len(all_max_feret_diams) > 1 else 0
    sd_min_ax_len = stdev(all_min_ax_lens) if len(all_min_ax_lens) > 1 else 0
    avg_max_feret = sum(all_max_feret_diams) / len(all_max_feret_diams)  if len(all_max_feret_diams) > 0 else 0
    avg_min_ax_len = sum(all_min_ax_lens) / len(all_min_ax_lens) if len(all_min_ax_lens) > 0 else 0
    print(f"Average cell MAX feret diameter: {avg_max_feret} sd: {sd_max_feret}")
    print(f"Average cell MIN axis length: {avg_min_ax_len} sd: {sd_min_ax_len}")

    dir = Path(os.path.expanduser(str(dir)))

    for p in dir.iterdir():
        if not p.name.endswith(cell_ext):
            continue

        cell_seg = _load_seg_mask(p)
        cell_seg = np.asarray(cell_seg).squeeze()

        if cell_seg.ndim != 2:
            continue

        for lab in label_values(cell_seg):
            mask = cell_seg == lab

            feret = cv2_max_feret_diameter(mask)
            minor = moment_minor_axis_length(mask)

            all_max_feret_diams.append(float(feret))
            all_min_ax_lens.append(float(minor))

            if minor > 0:
                max_feret_min_ax_ratio.append(float(feret / minor))

    sd_max_feret = float(np.std(all_max_feret_diams, ddof=1)) if len(all_max_feret_diams) > 1 else 0.0
    sd_min_ax_len = float(np.std(all_min_ax_lens, ddof=1)) if len(all_min_ax_lens) > 1 else 0.0
    avg_max_feret = float(np.mean(all_max_feret_diams)) if all_max_feret_diams else 0.0
    avg_min_ax_len = float(np.mean(all_min_ax_lens)) if all_min_ax_lens else 0.0
    print(f"Average cell CV2 max Feret-like diameter: {avg_max_feret} sd: {sd_max_feret}")
    print(f"Average cell CV2 minor-axis-like length: {avg_min_ax_len} sd: {sd_min_ax_len}")
    
    return float(avg_max_feret), max_feret_min_ax_ratio

def calc_average_cell_diameter(dir, cell_ext="_seg.npy"):
    return calc_average_cell_diameter_cv2(dir, cell_ext=cell_ext)

def calc_med_cell_p95(
    mask: Union[np.ndarray, torch.Tensor, str, Path, Sequence],
    med_cell_area: Optional[float] = None,
    ninety_five_perc_area: Optional[float] = None,
) -> tuple[Optional[float], Optional[float]]:
    cell_areas = []

    # normalize into an iterable of items
    if isinstance(mask, (np.ndarray, torch.Tensor)):
        mask_iter = mask
    elif isinstance(mask, (str, Path)):
        mask_iter = mask
    elif isinstance(mask, (list, tuple)):
        mask_iter = mask
    else:
        raise TypeError(f"`mask` must be ndarray/tensor/path/list/tuple, got {type(mask)}")

    for sigmask in mask_iter:
        # load/convert to numpy 2D
        if isinstance(sigmask, torch.Tensor):
            mask_np = sigmask.detach().cpu().numpy()
        elif isinstance(sigmask, np.ndarray):
            mask_np = sigmask
        elif isinstance(sigmask, (str, Path)):
            mask_np = np.load(str(sigmask), allow_pickle=True)
        else:
            raise ValueError(f"mask type must be torch, np.ndarray, or a path: {type(sigmask)}")

        ## accounting for squeezeing so no (H,W,1) etc.
        mask_np = np.asarray(mask_np).squeeze()
        if mask_np.ndim != 2:
            continue

        mask_np = mask_np.astype(np.int32, copy=False) 

        # collect component areas
        cell_areas.extend(instance_areas(mask_np))

    if cell_areas:
        med_cell_area = float(np.median(cell_areas))
        ninety_five_perc_area = float(np.percentile(cell_areas, 95))
    else:
        # if nothing found, keep provided defaults (but ensure they are floats)
        med_cell_area = med_cell_area
        ninety_five_perc_area = ninety_five_perc_area

    return med_cell_area, ninety_five_perc_area


def calc_med_cell_p95_from_loader(loader) -> tuple[float | None, float | None]:
    mcas, p95s = [], []

    for batch in loader:
        img, mask, image_path, padding, wh_og_dim, cht_binary, wgt_map = batch
        mca, p95 = calc_med_cell_p95(mask=mask)

        if isinstance(mca, (float, int)) and np.isfinite(mca):
            mcas.append(float(mca))
        if isinstance(p95, (float, int)) and np.isfinite(p95):
            p95s.append(float(p95))

    if not mcas or not p95s:
        return None, None
        print(f"No found cell areas: Median cell area or 95th perc")

    print(f"cell areas: median {float(np.median(mcas))} 95th percentile:  float(np.median(p95s)")
    return float(np.median(mcas)), float(np.median(p95s))

def resize_patch_height_by_cell(
    train_dir: Union[str, os.PathLike, Path],
    original_ph: int,
    original_cell_area: float,
    min_ph: int = 64,
    max_ph: int | None = None,
    comp_area: int | None = None):
    """
    Scale patch height based on (median) cell area.
    """
    ## calculate cell areas 
    if comp_area is None:
        
        train_dir = Path(train_dir).expanduser()
        seg_files = list(train_dir.rglob("*_seg.npy"))
        
        cell_areas: list[float] = []
        for pth in seg_files:
            if not pth.exists():
                continue
            hspc_np = np.load(pth, allow_pickle=True) ## load in hspcs masks numpy obj
            
            if isinstance(hspc_np, np.ndarray) and hspc_np.dtype == object and hspc_np.size == 1:
                hspc_np = hspc_np.item()
            if isinstance(hspc_np, dict):
                hspc_np = hspc_np["masks"]
            
            if hspc_np is None or np.size(hspc_np) == 0:
                continue ## skip meaningless
            cell_areas.extend(instance_areas(hspc_np))    
            
        if len(cell_areas) < 1:
            print(f"NO CELL AREAS FOUND:Patches keep original dimension {original_ph}x{original_ph}")
            return original_ph
          
        comp_area = float(np.median(cell_areas))
        p95_area = float(np.percentile(cell_areas, 95))
    else:
        p95_area = comp_area * 1.75 ## for run_unet where they cannot reasonably estimate p95

    ## guarding against non-finite values
    if not np.isfinite(comp_area) or not np.isfinite(original_cell_area) or comp_area <= 0 or original_cell_area <= 0:
        return original_ph

    linear_scale = round(sqrt(comp_area / original_cell_area))
    if linear_scale == 1:
        print(f"Patches keep original dimension {original_ph}x{original_ph}")
        return original_ph
    
    new_ph = int(original_ph * linear_scale)
    new_ph = max(min_ph, new_ph)
    if max_ph is not None:
        new_ph = min(max_ph, new_ph)
    
    ## our new patch height that reflects greater size
    print(f"Patches will be {new_ph}x{new_ph}: New cell area {comp_area} pix compared to {original_cell_area} pix")
    return new_ph, comp_area, p95_area

### adapted from  https://github.com/robomorelli/cell_counting_yellow/blob/master/utils.py
def label_bboxes_sorted(seg: np.ndarray) -> list[tuple[int, slice, slice]]:
    seg = np.asarray(seg).squeeze()

    if seg.ndim != 2:
        raise ValueError(f"Expected 2D segmentation mask, got shape {seg.shape}")

    ys, xs = np.nonzero(seg > 0)

    if ys.size == 0:
        return []

    labels_at_pixels = seg[ys, xs]
    labels, inv = np.unique(labels_at_pixels, return_inverse=True)

    h, w = seg.shape

    min_y = np.full(labels.size, h, dtype=np.int64)
    max_y = np.zeros(labels.size, dtype=np.int64)
    min_x = np.full(labels.size, w, dtype=np.int64)
    max_x = np.zeros(labels.size, dtype=np.int64)

    np.minimum.at(min_y, inv, ys)
    np.maximum.at(max_y, inv, ys)
    np.minimum.at(min_x, inv, xs)
    np.maximum.at(max_x, inv, xs)

    boxes = []
    for i, lab in enumerate(labels):
        boxes.append((
            int(lab),
            slice(int(min_y[i]), int(max_y[i]) + 1),
            slice(int(min_x[i]), int(max_x[i]) + 1),
        ))

    return boxes


def dilate_rect_cv2(binary: np.ndarray, size: int = 20, anchor=(-1, -1)) -> np.ndarray:
    binary = (binary > 0).astype(np.uint8)

    kernel = np.ones((int(size), int(size)), dtype=np.uint8)

    return cv2.dilate(
        binary,
        kernel,
        iterations=1,
        anchor=anchor,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def make_weight_map_additive_cv2_fullpatch(
    cell_seg: np.ndarray,
    sigma: float,
    maximum: float,
    *,
    ring_size: int = 20,
    dilation_anchor=(-1, -1),
) -> np.ndarray:
    cell_seg = np.asarray(cell_seg).squeeze()

    if cell_seg.ndim != 2:
        raise ValueError(f"Expected 2D cell_seg, got shape {cell_seg.shape}")

    hspcs_binary = (cell_seg > 0).astype(np.uint8)

    if hspcs_binary.max() < 1:
        return np.ones(cell_seg.shape, dtype=np.float32)

    hspcs_surround = dilate_rect_cv2(
        hspcs_binary,
        size=ring_size,
        anchor=dilation_anchor,
    )

    hspcs_ring = ((hspcs_surround > 0) & (hspcs_binary == 0)).astype(np.uint8)
    weighted_mask = np.zeros(cell_seg.shape, dtype=np.float32)
    boxes = label_bboxes_sorted(cell_seg)

    for _lab, sy, sx in boxes:
        new_image = np.zeros(cell_seg.shape, dtype=np.uint8)

        new_image[sy, sx] = hspcs_binary[sy, sx]
        inverted = np.where(new_image == 0, 1, 0).astype(np.uint8)
        distance = cv2.distanceTransform(
            inverted,
            distanceType=cv2.DIST_L2,
            maskSize=cv2.DIST_MASK_PRECISE,
        )

        distance = distance.astype(np.float32, copy=False)

        w = np.exp(
            -((distance ** 2) / (2.0 * (float(sigma) ** 2)))
        ).astype(np.float32)

        w[distance == 0] = 1.0

        weighted_mask = cv2.add(weighted_mask, w, mask=hspcs_ring)

    full_weight_mask = np.clip(weighted_mask, 1, weighted_mask.max())
    denom = float(full_weight_mask.max() - full_weight_mask.min())

    if denom <= 0:
        rescale_mask = np.ones(cell_seg.shape, dtype=np.float32)
    else:
        norm_weight_mask = (full_weight_mask - full_weight_mask.min()) / denom
        rescale_mask = (norm_weight_mask * (float(maximum) - 1.0)) + 1.0

    rescale_mask[hspcs_binary == 1] = float(maximum)

    return rescale_mask.astype(np.float32)

def legacy_ring_mask_skimage_scipy(cell_seg: np.ndarray, ring_size: int = 20) -> np.ndarray:
    """Recreate the historical skimage ring mask for fallback/validation use."""
    from skimage.morphology import dilation, footprint_rectangle
    hspcs_binary = (np.asarray(cell_seg).squeeze() > 0).astype(np.uint8)
    hspcs_inv = cv2.bitwise_not(hspcs_binary)
    hspcs_surround = dilation(hspcs_binary, footprint_rectangle((ring_size, ring_size)))
    hspcs_ring = cv2.bitwise_and(hspcs_inv, hspcs_surround.astype(np.uint8))
    return hspcs_ring.astype(np.uint8)

def make_weight_map_legacy_skimage_scipy(
    cell_seg: np.ndarray,
    sigma: float,
    maximum: float,
    *,
    ring_size: int = 20,
) -> np.ndarray:
    """Historical skimage/SciPy additive weight-map implementation.

    This function intentionally keeps the old dependency path and accumulation
    behavior available as an explicit fallback if validation of the CV2 backend
    is poor. It is not used by the default production wrapper.
    """
    from scipy.ndimage import distance_transform_edt, find_objects
    from skimage.segmentation import relabel_sequential

    cell_seg = np.asarray(cell_seg).squeeze()

    if cell_seg.ndim != 2:
        raise ValueError(f"Expected 2D cell_seg, got shape {cell_seg.shape}")

    if np.max(cell_seg) < 1:
        return np.ones((cell_seg.shape[0], cell_seg.shape[1]), dtype=np.float32)

    hspcs_binary = (cell_seg > 0).astype(np.uint8)
    hspcs_mask, _, _ = relabel_sequential(cell_seg)
    hspcs_objs = find_objects(hspcs_mask)
    hspcs_ring = legacy_ring_mask_skimage_scipy(cell_seg, ring_size=ring_size)

    weighted_mask = np.zeros((hspcs_mask.shape[0], hspcs_mask.shape[1]), dtype=np.float32)

    for obj in hspcs_objs:
        if obj is None:
            continue

        new_image = np.zeros_like(hspcs_mask, dtype=np.uint8)
        new_image[obj[0].start:obj[0].stop, obj[1].start:obj[1].stop] = hspcs_binary[obj]

        inverted = np.where(new_image == 0, 1, 0).astype(np.uint8)
        distance = distance_transform_edt(inverted)
        w = np.zeros((distance.shape[0], distance.shape[1]), dtype=np.float32)

        for i in range(distance.shape[0]):
            for j in range(distance.shape[1]):
                if distance[i, j] != 0:
                    w[i, j] = 1.0 * np.exp((-1 * (distance[i, j]) ** 2) / (2 * (sigma ** 2)))
                else:
                    w[i, j] = 1

            # Preserve the historical accumulation placement exactly.
            weighted_mask = cv2.add(weighted_mask, w, mask=hspcs_ring)

    full_weight_mask = np.clip(weighted_mask, 1, weighted_mask.max())
    norm_weight_mask = (full_weight_mask - full_weight_mask.min()) / (full_weight_mask.max() - full_weight_mask.min())
    rescale_mask = (norm_weight_mask) * (float(maximum) - 1) + 1
    rescale_mask[hspcs_binary == 1] = float(maximum)

    return rescale_mask.astype(np.float32)

def make_and_save_weights_cv2_additive(
    dir,
    sigma=4.1,
    maximum=7,
    print_img=False,
    cell_ext="_seg.npy",
    new_ext="_weight.npy",
    ring_size=20,
    dilation_anchor=(-1, -1),
):
    dir = Path(os.path.expanduser(str(dir)))

    for p in dir.iterdir():
        if not p.name.endswith(cell_ext):
            continue

        weight_path = Path(str(p).replace(cell_ext, new_ext))

        cell_seg = _load_seg_mask(p)

        rescale_mask = make_weight_map_additive_cv2_fullpatch(
            cell_seg,
            sigma=sigma,
            maximum=maximum,
            ring_size=ring_size,
            dilation_anchor=dilation_anchor,
        )

        np.save(weight_path, rescale_mask.astype(np.float32), allow_pickle=False)

        if print_img:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.imshow(rescale_mask, cmap="plasma")
            plt.show()


def make_and_save_weights_legacy_skimage_scipy(
    dir,
    sigma=4.1,
    maximum=7,
    print_img=False,
    cell_ext="_seg.npy",
    new_ext="_weight.npy",
    ring_size=20,
):
    dir = Path(os.path.expanduser(str(dir)))

    for p in dir.iterdir():
        if not p.name.endswith(cell_ext):
            continue

        weight_path = Path(str(p).replace(cell_ext, new_ext))
        cell_seg = _load_seg_mask(p)
        rescale_mask = make_weight_map_legacy_skimage_scipy(
            cell_seg,
            sigma=sigma,
            maximum=maximum,
            ring_size=ring_size,
        )

        np.save(weight_path, rescale_mask.astype(np.float32), allow_pickle=False)

        if print_img:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.imshow(rescale_mask, cmap="plasma")
            plt.show()


def make_and_save_weights(
    dir,
    sigma=4.1,
    maximum=7,
    print_img=False,
    cell_ext="_seg.npy",
    new_ext="_weight.npy",
    backend="cv2",
):
    if backend == "legacy":
        return make_and_save_weights_legacy_skimage_scipy(
            dir,
            sigma=sigma,
            maximum=maximum,
            print_img=print_img,
            cell_ext=cell_ext,
            new_ext=new_ext,
        )

    if backend != "cv2":
        raise ValueError(f"Unsupported weight-map backend {backend!r}; use 'cv2' or 'legacy'.")

    return make_and_save_weights_cv2_additive(
        dir,
        sigma=sigma,
        maximum=maximum,
        print_img=print_img,
        cell_ext=cell_ext,
        new_ext=new_ext,
    )

