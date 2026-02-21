from pathlib import Path
from PIL import Image
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import os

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

    full_img = Image.open(p).convert("RGB")
    cell_seg = Image.open(cell_seg_path).convert("RGB")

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

def plot_patch_boxes(ax, stride_pairs, patch_height, cht_final_dim, alpha=0.5):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    
    y0 = (cht_final_dim - patch_height) // 2
    
    # Choose a categorical colormap with enough distinct colors
    cmap = plt.get_cmap("tab20") 
    colors = [cmap(i / max(1, len(stride_pairs)-1)) for i in range(len(stride_pairs))]
    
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
):
    """Write a standalone SVG polygon in ORIGINAL image coordinates."""
    # corners expected as [[row, col], ...]
    pts = [f"{float(c):.3f},{float(r):.3f}" for r, c in bbox_corners_rc]
    pts_str = " ".join(pts)

    svg_txt = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(full_width)} {int(full_height)}">\n'
        f'  <polygon points="{pts_str}" fill="none" stroke="red" '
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
        )

def save_raw_gt_panel_png(
    *,
    raw_patch: np.ndarray,     # HW or HWC uint8 preferred
    gt_labels: np.ndarray,     # HW int labels
    save_path: str,
    gap_px: int = 2,
    seed: int = 42,
):
    """
    Save single PNG: [raw_patch][gap_px][random-colored GT]
    """
    raw = np.asarray(raw_patch)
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

    Image.fromarray(canvas, mode="RGB").save(save_path)
    return save_path        
