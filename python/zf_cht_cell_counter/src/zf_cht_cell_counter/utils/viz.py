from pathlib import Path
from PIL import Image
import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Sequence
import os

def _load_image_or_npy(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        arr = np.asarray(np.load(p, allow_pickle=False))
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        return arr
    return np.asarray(Image.open(p))
  
## from Codex -- 
def _hex_to_rgb01(hex_color: str) -> np.ndarray:
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        raise ValueError(f"Expected 6-char hex color, got: {hex_color}")
    
    return np.array([int(c[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)

def get_patch_colors(
    n_patches: int,
    cmap_name: str = "tab20",
    excluded_hex: Optional[Sequence[str]] = None,
    candidate_pool: int = 256,
) -> List[Tuple[float, float, float, float]]:
    """
    Return deterministic RGBA colors for patch indices [0, n_patches).
    excluded_hex represents keyence + chemscreen images
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    
    ## does not need color scheme
    if n_patches <= 0:
        return []

    cmap = plt.get_cmap(cmap_name)
    n_candidates = max(int(candidate_pool), n_patches + 8)
    candidates = np.asarray([cmap(i / max(1, n_candidates - 1)) for i in range(n_candidates)], dtype=np.float32)

    keep_idx = np.arange(n_candidates)
    if excluded_hex:
        remove_idx = set()
        cand_rgb = candidates[:, :3]
        for hx in excluded_hex:
            target = _hex_to_rgb01(hx)
            d2 = np.sum((cand_rgb - target[None, :]) ** 2, axis=1)
            for idx in np.argsort(d2):
                if int(idx) not in remove_idx:
                    remove_idx.add(int(idx))
                    break
        keep_idx = np.array([i for i in range(n_candidates) if i not in remove_idx], dtype=int)

    if keep_idx.size == 0:
        keep_idx = np.arange(n_candidates)

    if n_patches == 1:
        return [tuple(candidates[int(keep_idx[0])])]

    pick = np.linspace(0, keep_idx.size - 1, n_patches).round().astype(int)
    return [tuple(candidates[int(keep_idx[i])]) for i in pick]

def _add_colored_border(
    img_rgb: np.ndarray,
    border_color: Tuple[float, float, float, float] | Tuple[float, float, float],
    border_frac: float,
    border_alpha: Optional[float] = None,
) -> np.ndarray:
    """Add a border with optional alpha."""
    out = np.asarray(img_rgb).copy()
    if out.ndim != 3 or out.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H,W,3), got {out.shape}")

    h, w = out.shape[:2]
    border_px = max(1, int(round(min(h, w) * float(border_frac))))

    color_arr = np.asarray(border_color, dtype=np.float32)
    if color_arr.size < 3:
        raise ValueError("border_color must contain at least 3 channels (RGB)")

    border_rgb = np.clip(color_arr[:3], 0.0, 1.0) * 255.0
    if border_alpha is None:
        border_alpha = float(color_arr[3]) if color_arr.size >= 4 else 1.0
    a = float(np.clip(border_alpha, 0.0, 1.0))

    def _paint(region: np.ndarray) -> np.ndarray:
        if a >= 1.0:
            region[...] = border_rgb.astype(np.uint8)
            return region
        blended = ((1.0 - a) * region.astype(np.float32)) + (a * border_rgb[None, None, :])
        region[...] = np.clip(blended, 0, 255).astype(np.uint8)
        return region

    _paint(out[:border_px, :, :])
    _paint(out[-border_px:, :, :])
    _paint(out[:, :border_px, :])
    _paint(out[:, -border_px:, :])
    return out
  
def rgba_to_hex(color: Tuple[float, float, float, float] | Tuple[float, float, float]) -> str:
    rgb = np.asarray(color[:3], dtype=np.float32)
    rgb = np.clip(rgb, 0.0, 1.0)
    rgb255 = (rgb * 255.0).astype(np.uint8)
    return f"#{rgb255[0]:02x}{rgb255[1]:02x}{rgb255[2]:02x}"

def randomized_label_map(label_image: np.ndarray, seed: int = 42, cmap_name="hsv"):
    
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lbl = np.asarray(label_image).astype(np.int32, copy=False)
    if lbl.ndim != 2:
        raise ValueError(f"Expected 2D label image, got shape {lbl.shape}")

    labels = np.unique(lbl)
    labels = labels[labels != 0]
    n = labels.size

    lut = np.zeros(int(lbl.max()) + 1, dtype=np.float32)

    if n > 0:
        rng = np.random.default_rng(seed)
        vals = (np.arange(n, dtype=np.float32) + 0.5) / n  # now will be well separated
        rng.shuffle(vals)
        lut[labels] = vals

    v = lut[lbl]
    cmap = plt.get_cmap(cmap_name)
    rgb = (cmap(v)[..., :3] * 255).astype(np.uint8)
    rgb[lbl == 0] = 0 ## force 0 to black
    return rgb
  
def create_stack_img(img_png_path, down_path="stitched", cell_seg_ext="_cellseg.png", layout="h", gap=5):
    """
    Open an image and its corresponding cell-segmentation image (same name + cell_seg_ext)
    located in p.parent/down_path, and return a stacked PIL.Image.

    No resizing. Adds black padding so both images keep original size.
    Includes a gap (in pixels) between the two images.
    layout: "h" (side-by-side) or "v" (top-to-bottom)
    """
    p = Path(img_png_path)

    if not p.exists():
        raise FileNotFoundError(f"Base image not found: {p}")

    cell_seg_path = p.parent / down_path / f"{p.stem}{cell_seg_ext}"
    if not cell_seg_path.exists():
        raise FileNotFoundError(f"Cell-seg image not found: {cell_seg_path}")

    full_img = Image.fromarray(_load_image_or_npy(p).astype(np.uint8)).convert("RGB")
    cell_seg = Image.fromarray(_load_image_or_npy(cell_seg_path).astype(np.uint8)).convert("RGB")
    w1, h1 = full_img.size
    w2, h2 = cell_seg.size
    
    canvas_w = max(w1, w2)
    canvas_h = h1 + gap + h2
    stacked = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    x1 = (canvas_w - w1) // 2
    x2 = (canvas_w - w2) // 2
    stacked.paste(full_img, (x1, 0))
    stacked.paste(cell_seg, (x2, h1 + gap))

    return stacked

def plot_patch_boxes(
    ax,
    stride_pairs,
    patch_height,
    cht_final_dim,
    alpha=0.5,
    excluded_hex: Optional[Sequence[str]] = None,
    cmap_name: str = "tab20", 
    ):
    from matplotlib.patches import Rectangle
    
    y0 = (cht_final_dim - patch_height) // 2

    colors = get_patch_colors(len(stride_pairs), cmap_name=cmap_name, excluded_hex=excluded_hex)
    
    for idx, (start_x, end_x) in enumerate(stride_pairs):
        ax.add_patch(Rectangle(
            (start_x, y0),
            end_x - start_x,
            patch_height,
            fill=False,
            lw=1,
            edgecolor=colors[idx],
            alpha=alpha
        ))

def rotate_xy_about_center(x: float, y: float, cx: float, cy: float, angle_deg: float):
    """Rotate (x, y) around (cx, cy) by angle_deg in image coordinates."""
    theta = np.deg2rad(angle_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dx, dy = (x - cx), (y - cy)
    xr = cx + (cos_t * dx - sin_t * dy)
    yr = cy + (sin_t * dx + cos_t * dy)
    return xr, yr

def save_bbox_svg(
    svg_path: str,
    bbox_corners_rc: np.ndarray,
    full_width: int,
    full_height: int,
    stroke_width: int = 2,
    stroke_color: str = "#C0C0C0",
):
    """Write a standalone SVG polygon in ORIGINAL image coordinates."""
    # corners expected as [[row, col], ...]
    pts = [f"{float(c):.3f},{float(r):.3f}" for r, c in bbox_corners_rc]
    pts_str = " ".join(pts)

    svg_txt = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(full_width)} {int(full_height)}">\n'
        f'  <polygon points="{pts_str}" fill="none" stroke="{stroke_color}" '
        f'stroke-width="{stroke_width}"/>\n'
        f'</svg>\n'
    )

    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg_txt)

def export_unrotated_bbox_svg(
    *,
    bbox_svg_dir: Optional[str],
    root_name: str,
    bb_minr: float,
    bb_minc: float,
    bb_maxr: float,
    bb_maxc: float,
    flip_lr: bool,
    width_img: int,
    root_name_spec: Dict[str, Any],
    rot_angle_true: float,
    svg_suffix: str = "bbox",
    invert_angle: bool = False,
    stroke_color: str = "#C0C0C0",
) -> Optional[str]:
    if bbox_svg_dir is None:
        return None
    os.makedirs(bbox_svg_dir, exist_ok=True)

    corners_rot_rc = np.array(
        [
            [bb_minr, bb_minc],
            [bb_minr, bb_maxc],
            [bb_maxr, bb_maxc],
            [bb_maxr, bb_minc],
        ],
        dtype=np.float32,
    )

    full_h = int(root_name_spec["full_height"])
    full_w = int(root_name_spec["full_width"])
    cx = float(root_name_spec["x_mask"])
    cy = float(root_name_spec["y_mask"]) 

    ang = float(-rot_angle_true) if invert_angle else float(rot_angle_true)

    corners_orig_rc = []
    for r_rot, c_rot in corners_rot_rc:
        if flip_lr:
            c_pre = float(width_img - c_rot)
            r_pre = float(r_rot)
        else:
            c_pre, r_pre = rotate_xy_about_center(
                x=float(c_rot),
                y=float(r_rot),
                cx=cx,
                cy=cy,
                angle_deg=ang,
            )

        r_pre = float(np.clip(r_pre, 0, full_h))
        c_pre = float(np.clip(c_pre, 0, full_w))
        corners_orig_rc.append([r_pre, c_pre])

    bbox_svg_path = os.path.join(bbox_svg_dir, f"{root_name}_{svg_suffix}.svg")
    save_bbox_svg(
        svg_path=bbox_svg_path,
        bbox_corners_rc=np.asarray(corners_orig_rc, dtype=np.float32),
        full_width=full_w,
        full_height=full_h,
        stroke_color=stroke_color,
    )
    return bbox_svg_path

def export_patch_svgs(
    *,
    stride_pairs: List[Tuple[int, int]],
    patch_height: int,
    cht_final_dim: int,
    center_r: int,
    center_c: int,
    height_img: int,
    width_img: int,
    flip_lr: bool,
    rot_angle_true: float,
    root_name_spec: Dict[str, Any],
    root_name: str,
    patch_bbox_svg_dir: Optional[str],
    excluded_hex: Optional[Sequence[str]] = None,
    cmap_name: str = "tab20",
):
    """
    Each patch window is:
      rows: [0, patch_height)
      cols: [p0, p0 + patch_height)
    in the *crop_and_pad* coordinate system.

    crop_and_pad origin in rotated full-image coords is:
      (bb_minr - pad_minr, bb_minc - pad_minc)
    """
    ## matches create crop logic
    half_cht_dim = cht_final_dim // 2
    half_patch_dim = patch_height // 2
    bbp_minr = center_r - half_patch_dim
    bbp_maxr = center_r + half_patch_dim
    bbp_minc = center_c - half_cht_dim
    bbp_maxc = center_c + half_cht_dim
    padp_minr = max(0, -bbp_minr)
    padp_maxr = max(0, bbp_maxr - height_img)
    padp_minc = max(0, -bbp_minc)
    padp_maxc = max(0, bbp_maxc - width_img)
    
    bbp_minr = max(0, bbp_minr)
    bbp_maxr = min(height_img, bbp_maxr)
    bbp_minc = max(0, bbp_minc)
    bbp_maxc = min(width_img, bbp_maxc)

    if patch_bbox_svg_dir is None:
        return

    # origin of the *padded* crop in rotated full-image coords
    crop0_r = int(bbp_minr) - int(padp_minr)
    crop0_c = int(bbp_minc) - int(padp_minc)
    patch_colors = get_patch_colors(len(stride_pairs), cmap_name=cmap_name, excluded_hex=excluded_hex)

    for idx, (p0, p1) in enumerate(stride_pairs):

        patch_minr = crop0_r + 0
        patch_maxr = crop0_r + int(patch_height)
        patch_minc = crop0_c + int(p0)
        patch_maxc = patch_minc + int(patch_height)

        export_unrotated_bbox_svg(
            bbox_svg_dir=patch_bbox_svg_dir,
            root_name=f"{root_name}_p{idx:02d}",
            bb_minr=float(patch_minr),
            bb_minc=float(patch_minc),
            bb_maxr=float(patch_maxr),
            bb_maxc=float(patch_maxc),
            flip_lr=bool(flip_lr),
            width_img=int(width_img),
            root_name_spec=root_name_spec,
            rot_angle_true=float(rot_angle_true),
            svg_suffix="patch",
            stroke_color=rgba_to_hex(patch_colors[idx]),
        )

def save_raw_gt_panel_png(
    *,
    raw_patch: np.ndarray,     # HW or HWC uint8 preferred
    gt_labels: np.ndarray,     # HW int labels
    save_path: str,
    gap_px: int = 2,
    seed: int = 42,
    border_color: Optional[Tuple[float, float, float, float] | Tuple[float, float, float]] = None,
    border_frac: float = 1.0 / 16.0,
    border_alpha: Optional[float] = None,
):
    """
    Save single PNG: [raw_patch][gap_px][random-colored GT]
    """
    raw = _load_image_or_npy(raw_path)
    if raw.ndim == 2:
        raw_rgb = np.stack([raw, raw, raw], axis=-1)
    elif raw.ndim == 3 and raw.shape[2] == 3:
        raw_rgb = raw
    else:
        raise ValueError(f"raw_patch must be HW or HWC(3), got {raw.shape}")

    if raw_rgb.dtype != np.uint8:
        raw_rgb = np.clip(raw_rgb, 0, 255).astype(np.uint8)

    gt_rgb = randomized_label_map(gt_labels, seed=43210)

    h, w = raw_rgb.shape[:2]
    if gt_rgb.shape[:2] != (h, w):
        raise ValueError(f"GT shape {gt_rgb.shape[:2]} must match raw {h,w}")

    canvas = np.zeros((h, w + gap_px + w, 3), dtype=np.uint8)
    canvas[:, :w, :] = raw_rgb
    canvas[:, w + gap_px : w + gap_px + w, :] = gt_rgb

    if border_color is not None:
        canvas = _add_colored_border(
            canvas,
            border_color=border_color,
            border_frac=border_frac,
            border_alpha=border_alpha,
        )
        
    Image.fromarray(canvas, mode="RGB").save(save_path)
    return save_path        

def save_gt_png(
    *,
    gt_labels: np.ndarray,     # HW int labels
    save_path: str,
    instance_color: bool = True,
    seed: int = 42,
    border_color: Optional[Tuple[float, float, float, float] | Tuple[float, float, float]] = None,
    border_frac: float = 1.0 / 32.0,
    border_alpha: Optional[float] = None,
):    

    """
    Save single PNG: [random-colored GT or black/white-colored GT]
    """
    if instance_color:
        gt_rgb = randomized_label_map(gt_labels, seed=43210)
        if border_color is not None:
            gt_rgb = _add_colored_border(
                gt_rgb,
                border_color=border_color,
                border_frac=border_frac,
                border_alpha=border_alpha,
            )
        Image.fromarray(gt_rgb, mode="RGB").save(save_path)
    else:
        bw = (gt_labels > 0).astype(np.uint8) * 255  # 0 or 255
        if border_color is not None:
            bw_rgb = np.stack([bw, bw, bw], axis=-1)
            bw_rgb = _add_colored_border(
                bw_rgb,
                border_color=border_color,
                border_frac=border_frac,
                border_alpha=border_alpha,
            )
            Image.fromarray(bw_rgb, mode="RGB").save(save_path)
        else:
            Image.fromarray(bw, mode="L").save(save_path)
  
    return save_path             

def save_rgb_png(
    *,
    rgb_img: np.ndarray,      # HWC(3) uint8 preferred
    save_path: str,
    border_color: Optional[Tuple[float, float, float, float] | Tuple[float, float, float]] = None,
    border_frac: float = 1.0 / 16.0,
    border_alpha: Optional[float] = None,
):
    """Save RGB patch PNG with optional colored border."""
    arr = np.asarray(rgb_img)
    ## repeat as greyscale
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pass
    else:
        raise ValueError(f"rgb_img must be HW or HWC(3), got {arr.shape}")

    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if border_color is not None:
        arr = _add_colored_border(
            arr,
            border_color=border_color,
            border_frac=border_frac,
            border_alpha=border_alpha,
        )

    Image.fromarray(arr, mode="RGB").save(save_path)
    return save_path
  
def map_tp_fp_fn(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    iou_threshold: float = 0.5,
    tp_color = (0, 255, 180),     # bright mint
    fp_color = (255, 64, 200),    # bright magenta
    fn_color = (80, 170, 255),    # lighter sky blue
    alpha = 0.8,
    roi_style: str = "outline",
    background: np.ndarray | Image.Image | str | os.PathLike | None = None,
    save_path: str | os.PathLike | None = None,
):
    """
    Build a TP/FP/FN map from labeled GT and prediction masks.

    Args:
        gt_masks: 2D integer instance mask (0 background, 1..N cells).
        pred_masks: 2D integer instance mask (0 background, 1..M cells).
        iou_threshold: IoU threshold used for TP matching.
        tp_color/fp_color/fn_color: RGB color tuple in [0,255] or matplotlib color.
        roi_style: "outline" for object contours or "bbox" for axis-aligned boxes.
        alpha: Overlay opacity in [0,1].
        background: Optional base image used for overlay. Accepts:
            - HW or HWC ndarray,
            - PIL.Image,
            - file path to an image.

    Returns:
        overlay (uint8 HWC): Visualization image.
        summary (dict): tp/fp/fn counts, matched GT/pred ids, and IoU matrix.
    """
    from zf_cht_cell_counter.eval.metrics import _intersection_over_union
    from scipy.optimize import linear_sum_assignment
    from scipy.ndimage import binary_erosion
    from matplotlib.colors import to_rgb
    import matplotlib.pyplot as plt
    
    gt = np.asarray(gt_masks)
    pred = np.asarray(pred_masks)
    if gt.ndim != 2 or pred.ndim != 2:
        raise ValueError(f"gt_masks and pred_masks must both be 2D, got {gt.shape=} and {pred.shape=}")
    if gt.shape != pred.shape:
        raise ValueError(f"gt_masks and pred_masks must have same shape, got {gt.shape} vs {pred.shape}")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must be in [0,1], got {alpha}")
    if roi_style not in {"outline", "bbox"}:
        raise ValueError(f"roi_style must be 'outline' or 'bbox', got {roi_style}")

    if not np.issubdtype(gt.dtype, np.integer):
        gt = gt.astype(np.int32, copy=False)
    if not np.issubdtype(pred.dtype, np.integer):
        pred = pred.astype(np.int32, copy=False)

    gt_labels = np.unique(gt)
    pred_labels = np.unique(pred)
    gt_labels = gt_labels[gt_labels != 0]
    pred_labels = pred_labels[pred_labels != 0]
    gt_label_set = {int(x) for x in gt_labels.tolist()}
    pred_label_set = {int(x) for x in pred_labels.tolist()}

    # _intersection_over_union returns a matrix indexed by label-id where
    # row/col 0 corresponds to background (label=0).
    # For TP/FP/FN matching we only care about *instances* (labels 1..N),
    # so we drop the background row and column.
    # Result: iou contains pairwise IoU for GT instances vs predicted instances.
    iou_full = _intersection_over_union(gt, pred)
    iou = iou_full[1:, 1:]

    matched_gt = set()
    matched_pred = set()    
    if iou.size > 0:
        n_min = min(iou.shape[0], iou.shape[1])
        costs = -(iou >= iou_threshold).astype(float) - iou / (2 * max(1, n_min))
        gt_ind, pred_ind = linear_sum_assignment(costs)
        for gi, pi in zip(gt_ind, pred_ind):
            if iou[gi, pi] >= iou_threshold:
                # iou is indexed by label-id after removing background:
                # iou[row=0, col=0] corresponds to label id 1.
                gt_id = int(gi + 1)
                pred_id = int(pi + 1)
                # Guard for sparse/non-contiguous labels where max label id can
                # exceed the number of present instances.
                if gt_id in gt_label_set and pred_id in pred_label_set:
                    matched_gt.add(gt_id)
                    matched_pred.add(pred_id)
                    
    fp_ids = {int(x) for x in pred_labels.tolist()} - matched_pred
    fn_ids = {int(x) for x in gt_labels.tolist()} - matched_gt

    def _color_to_uint8(c):
        if isinstance(c, str):
            rgb = to_rgb(c)
            return tuple(int(round(v * 255)) for v in rgb)
        if len(c) != 3:
            raise ValueError(f"Color must be RGB length-3, got {c}")
        return tuple(int(np.clip(v, 0, 255)) for v in c)

    tp_rgb = np.array(_color_to_uint8(tp_color), dtype=np.uint8)
    fp_rgb = np.array(_color_to_uint8(fp_color), dtype=np.uint8)
    fn_rgb = np.array(_color_to_uint8(fn_color), dtype=np.uint8)

    def _load_background_image(bg_source):
        if bg_source is None:
            return None
        if isinstance(bg_source, (str, os.PathLike, Path)):
            with Image.open(bg_source) as img:
                bg = np.asarray(img.convert("RGB"))
        elif isinstance(bg_source, Image.Image):
            bg = np.asarray(bg_source.convert("RGB"))
        else:
            bg = np.asarray(bg_source)
        if bg.ndim == 2:
            bg = np.stack([bg, bg, bg], axis=-1)
        if bg.ndim != 3 or bg.shape[2] < 3:
            raise ValueError(
                f"background must be HW, HWC (>=3 channels), PIL image, or image path; got shape {bg.shape}"
            )
        if np.issubdtype(bg.dtype, np.floating): ## support 0-1 floats
            max_val = float(np.nanmax(bg)) if bg.size else 0.0
            scale = 255.0 if max_val <= 1.0 else 1.0
            bg = bg * scale
            
        return np.clip(bg[..., :3], 0, 255).astype(np.uint8)

    h, w = gt.shape
    bg = _load_background_image(background)
    if bg is None:
        base = np.zeros((h, w, 3), dtype=np.uint8)
    else:
        if bg.shape[:2] != (h, w):
            raise ValueError(f"background spatial shape {bg.shape[:2]} does not match masks {(h, w)}")
        base = bg

    overlay = base.astype(np.float32)

    def _object_roi(label_map, obj_id):
        obj = label_map == obj_id
        if roi_style == "bbox":
            ys, xs = np.nonzero(obj)
            if ys.size == 0:
                return np.zeros_like(obj, dtype=bool)
            roi = np.zeros_like(obj)
            roi[ys.min(): ys.max() + 1, xs.min()] = True
            roi[ys.min(): ys.max() + 1, xs.max()] = True
            roi[ys.min(), xs.min(): xs.max() + 1] = True
            roi[ys.max(), xs.min(): xs.max() + 1] = True
            return roi
        eroded = binary_erosion(obj)
        return obj & (~eroded)

    for pid in matched_pred:
        roi = _object_roi(pred, pid)
        overlay[roi] = (1.0 - alpha) * overlay[roi] + alpha * tp_rgb

    for pid in fp_ids:
        roi = _object_roi(pred, pid)
        overlay[roi] = (1.0 - alpha) * overlay[roi] + alpha * fp_rgb

    for gid in fn_ids:
        roi = _object_roi(gt, gid)
        overlay[roi] = (1.0 - alpha) * overlay[roi] + alpha * fn_rgb
    
    overlay_uint8 = np.clip(overlay, 0, 255).astype(np.uint8)

    summary = {
        "tp": len(matched_pred),
        "fp": len(fp_ids),
        "fn": len(fn_ids),
        "iou_threshold": float(iou_threshold),
        "matched_gt_ids": sorted(matched_gt),
        "matched_pred_ids": sorted(matched_pred),
        "fp_pred_ids": sorted(fp_ids),
        "fn_gt_ids": sorted(fn_ids),
        "iou_matrix": iou,
    }
    
    f1 = 0.0 if (2 * summary["tp"] + summary["fp"] + summary["fn"]) == 0 else (
        2 * summary["tp"] / (2 * summary["tp"] + summary["fp"] + summary["fn"])
    )    
    
    if save_path is not None:
        save_target = Path(save_path)
        save_target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(overlay_uint8).save(save_target)
    
    return np.clip(overlay, 0, 255).astype(np.uint8), summary

def save_stitched_seg_weight_panel(
    *,
    file_path: str | os.PathLike,
    save_dir: str | os.PathLike,
    span: Optional[Tuple[int, int]] = None,
    seed: int = 43210,
):
    """
    Save a one-off stitched visualization panel for a single base image path with:
      - top: raw image
      - middle: randomized instance map from ``*_seg.npy``
      - bottom: inferno heatmap from ``*_weight.npy``

    A vertical weight-map colorbar is placed on the left side and spans the
    full panel height. No interpolation is used for any image.

    Args:
        file_path: Path to the base stitched image file, e.g. ``.../sample_01.png``.
            Matching files are resolved as ``.../sample_01_seg.npy`` and
            ``.../sample_01_weight.npy`` in the same directory.
        save_dir: Output directory for the panel PNG.
        span: Optional ``(start_h, end_h)`` row-range to visualize, e.g. ``(200, 450)``.
        seed: Seed forwarded to ``randomized_label_map``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw_path = Path(file_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"file_path does not exist: {raw_path}")
    if not raw_path.is_file():
        raise ValueError(f"file_path must point to a file, got: {raw_path}")

    root_name = raw_path.stem
    seg_path = raw_path.with_name(f"{root_name}_seg.npy")
    weight_path = raw_path.with_name(f"{root_name}_weight.npy")

    if not seg_path.exists():
        raise FileNotFoundError(f"Missing seg file: {seg_path}")
    if not weight_path.exists():
        raise FileNotFoundError(f"Missing weight file: {weight_path}")

    raw = np.asarray(Image.open(raw_path))
    seg = np.asarray(np.load(seg_path, allow_pickle=False))
    weight = np.asarray(np.load(weight_path, allow_pickle=False))

    if raw.ndim == 2:
        raw = np.stack([raw, raw, raw], axis=-1)

    if raw.ndim != 3 or raw.shape[2] not in (3, 4):
        raise ValueError(f"Expected raw image to be HW or HWC(3/4), got {raw.shape}")

    if raw.shape[2] == 4:
        raw = raw[..., :3]

    if seg.ndim != 2 or weight.ndim != 2:
        raise ValueError(
            f"Expected seg/weight arrays to be 2D, got {seg.shape=} and {weight.shape=}"
        )

    if seg.shape != weight.shape:
        raise ValueError(f"seg and weight must match shape, got {seg.shape} vs {weight.shape}")

    if raw.shape[:2] != seg.shape:
        raise ValueError(f"raw and seg dimensions must match, got {raw.shape[:2]} vs {seg.shape}")

    h = raw.shape[0]

    if span is None:
        row_slice = slice(0, h)
    else:
        start_h, end_h = int(span[0]), int(span[1])
        if start_h < 0 or end_h > h or start_h >= end_h:
            raise ValueError(f"Invalid span {span} for image height {h}")
        row_slice = slice(start_h, end_h)

    raw_view = raw[row_slice, ...]
    seg_view = seg[row_slice, ...]
    weight_view = weight[row_slice, ...]

    seg_rgb = randomized_label_map(seg_view, seed=seed)

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    view_h, view_w = raw_view.shape[:2]
    image_width_in = 8.0
    panel_height_in = image_width_in * view_h / max(view_w, 1)
    total_panel_height_in = 3.0 * panel_height_in
    
    # Ratio-based left layout
    tick_label_width_in = image_width_in / 6.0   # tick-label/text space = 1/6 image width
    cbar_width_in = image_width_in / 4.0         # colorbar width = 1/4 image width
    cbar_to_img_gap_in = 0.03 * image_width_in   # small gap
    right_margin_in = 0.0
    
    cbar_tick_fontsize = 56
    
    fig_width_in = (
        tick_label_width_in
        + cbar_width_in
        + cbar_to_img_gap_in
        + image_width_in
        + right_margin_in
    )
    fig_height_in = total_panel_height_in
    
    fig = plt.figure(
        figsize=(fig_width_in, fig_height_in),
        constrained_layout=False,
    )
    
    # Convert inch positions to figure fractions
    x_cbar = tick_label_width_in / fig_width_in
    w_cbar = cbar_width_in / fig_width_in
    
    x_img = (tick_label_width_in + cbar_width_in + cbar_to_img_gap_in) / fig_width_in
    w_img = image_width_in / fig_width_in
    
    h_panel = panel_height_in / fig_height_in
    
    ax_wgt = fig.add_axes([x_img, 0.0, w_img, h_panel])
    ax_seg = fig.add_axes([x_img, h_panel, w_img, h_panel])
    ax_img = fig.add_axes([x_img, 2.0 * h_panel, w_img, h_panel])
    
    cax = fig.add_axes([x_cbar, 0.0, w_cbar, 1.0])
    imshow_kwargs = dict(
        interpolation="nearest",
        resample=False,
        aspect="auto",
    )

    ax_img.imshow(raw_view, **imshow_kwargs)
    ax_img.axis("off")

    ax_seg.imshow(seg_rgb, **imshow_kwargs)
    ax_seg.axis("off")

    w_im = ax_wgt.imshow(
        weight_view,
        cmap="inferno",
        **imshow_kwargs,
    )
    ax_wgt.axis("off")

    cb = fig.colorbar(w_im, cax=cax)

    cb.ax.tick_params(
        axis="y",
        which="both",
        labelsize=cbar_tick_fontsize,
        right=False,
        left=True,
        labelright=False,
        labelleft=True,
        direction="out",
        length=2,
        pad=2,
    )
    cb.outline.set_linewidth(0.5)

    cax.yaxis.set_ticks_position("left")
    cax.yaxis.set_label_position("left")
    cax.set_xticks([])

    save_path = save_dir / f"{root_name}_seg_weight_panel.png"

    fig.savefig(
        save_path,
        dpi=300,
        pad_inches=0,
    )

    plt.close(fig)

    return save_path
