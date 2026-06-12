import os
import re
from math import sin, cos, radians, sqrt
from datetime import datetime
from typing import Optional, Union
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from torchvision.io import decode_image, ImageReadMode
from scipy.optimize import linear_sum_assignment

# For reading ImageJ .roi files
from zf_cht_cell_counter.eval.read_roi import read_roi_file
from zf_cht_cell_counter.eval.metrics import average_precision
from zf_cht_cell_counter.utils.viz import map_tp_fp_fn

from zf_cht_cell_counter.utils.image_io  import path_to_np_rgbconv, _load_seg_mask
from zf_cht_cell_counter.postproc.segment import segment_cells_watershed_from_probs_rel

def match_cells_to_rois_hungarian(cell_seg, 
                                  notperf_cell_indices, 
                                  notperf_roi_pairs, 
                                  min_pos_dis):

    from scipy.optimize import linear_sum_assignment
    from math import sqrt

    """
     one-to-one assignment between unmatched cells and ROI points using the hungrian cost-reduction algo
    args:
        cell_seg (np.ndarray): 2d cell segmentation groung truth
        notperf_cell_indices (list of paired terms): cell indices where there is not an exact match
        notperf_roi_pairs (list of paired terms): cell indices where there is not an exact match in point samples (ROI)
        min_pos_dis (flt): minimum distance between cell-center and point to be considered "matched" cell
    returns:
        used_cells: list of matched cell labels
        used_rois: list of matched (y, x) roi pairs
    """
    cell_centers = []
    for cell in notperf_cell_indices:
        ys, xs = np.where(cell_seg == cell)
        center_y = ys.mean()
        center_x = xs.mean()
        cell_centers.append((center_y, center_x))
    
    # cost matrix of distances
    cost_matrix = np.zeros((len(cell_centers), len(notperf_roi_pairs)), dtype=np.float32)
    
    for i, (cy, cx) in enumerate(cell_centers):
        for j, (ry, rx) in enumerate(notperf_roi_pairs):
            dist = sqrt((cy - ry)**2 + (cx - rx)**2)
            cost_matrix[i, j] = dist

    # optimal assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # apply threshold to filter out distant matches
    used_cells = []
    used_rois = []
    for i, j in zip(row_ind, col_ind):
        if cost_matrix[i, j] <= min_pos_dis:
            used_cells.append(notperf_cell_indices[i])
            used_rois.append(notperf_roi_pairs[j])
    
    return used_cells, used_rois

def rotate_points_like_skimage(pts_xy: np.ndarray, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    """
    Rotate (x,y) points around (cx,cy) so they align with skimage.rotate(img, angle_deg, center=(cx,cy)).
    Note: image coords have y pointing down, so we use -angle here.
    """
    pts = np.asarray(pts_xy, dtype=np.float32)
    th = -radians(angle_deg)  ## CCW rotation https://scikit-image.org/docs/0.23.x/api/skimage.transform.html#skimage.transform.rotate
    c, s = cos(th), sin(th)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    x_new = cx + c*dx - s*dy
    y_new = cy + s*dx + c*dy
    return np.column_stack([x_new, y_new])

def map_rois_full_to_canvas_simple(  # (N,2) as [[x,y],...] in ORIGINAL full image coords
    roi_xy_full: np.ndarray,
    row: pd.Series) -> np.ndarray:
    """
    Returns (N,2) int array of [(y_canvas, x_canvas), ...] on the assembled prob-map canvas.
        Required row fields (aliases allowed):
      flip_lr: bool
      rot_angle_deg or rot_angle: float (CCW, as used in skimage.rotate)
      cx or x_mask: float   (rotation center x)
      cy or y_mask: float   (rotation center y)
      full_W or orig_W or width_img: int (FULL image width; required if flip_lr=True)
      bb_minr, bb_minc, pad_minr, pad_minc: int
      patch_height: int
      cht_final_dim: int
    """
    def sget(names, *, required=True): ## function to get row value for many alias
        if isinstance(names, str):
            names = [names]
        for n in names:
            if n in row.index:
                return row[n]
        if required:
            raise KeyError(f"Missing required key (tried aliases): {names}")
        return None

    flip_lr       = bool(sget("flip_lr"))
    rot_angle_deg = float(sget(["rot_angle_deg", "rot_angle"], required=False) or 0.0)
    cx            = float(sget(["cx", "x_mask"]))
    cy            = float(sget(["cy", "y_mask"]))
    full_W        = sget(["full_W", "orig_W", "width_img"], required=False)
    if flip_lr and full_W is None:
        raise KeyError("flip_lr=True but row has no 'full_W'/'orig_W'/'width_img' (need FULL image width for flip).")
    full_W        = int(full_W) if full_W is not None else None
    center_r  = int(sget("center_r"))
    center_c  = int(sget("center_c"))
    patch_height  = int(sget("patch_height"))
    cht_final_dim = int(sget("cht_final_dim"))

    pts = np.asarray(roi_xy_full, dtype=np.float32)  # (x,y) in full-image coords

    # flip or rotate
    if flip_lr:
        # horizontal flip
        x = (full_W - 1) - pts[:, 0]
        y = pts[:, 1]
        pts_rot = np.column_stack([x, y])
    else:
        if abs(rot_angle_deg) > 1e-6: ## tolerance for small angles
            pts_rot = rotate_points_like_skimage(pts, cx, cy, rot_angle_deg)
        else:
            pts_rot = pts
    half_cht_dim = cht_final_dim // 2
    half_patch_dim = patch_height // 2
    ## bounding box dimensions dealing with sizing issues
    bb_minr = center_r - half_patch_dim
    bb_maxr = center_r + half_patch_dim
    ## now for columns
    bb_minc = center_c - half_cht_dim
    bb_maxc = center_c + half_cht_dim
    # Compute padding 
    pad_minr = max(0, -bb_minr)
    pad_minc = max(0, -bb_minc)
    # Clip bounding box coordinates to stay inside image
    bb_minr = max(0, bb_minr)
    bb_minc = max(0, bb_minc)

    ## translate back to original padding
    x_original = (pts_rot[:, 0] - bb_minc) + pad_minc ## CHECK THIS
    y_original = (pts_rot[:, 1] - bb_minr) + pad_minr ##CHECK THIS

    # 4) round + clip, and return as (y,x) for array indexing
    y_round = np.rint(y_original).astype(np.intp, copy=False)
    x_round = np.rint(x_original).astype(np.intp, copy=False)

    y = np.clip(y_round, 0, patch_height - 1)
    x = np.clip(x_round, 0, cht_final_dim - 1)
    print(y,x)
    return np.column_stack([y, x])

def compute_annot_agreement_hungarian(roi_dir: str, 
                                      root_dir: str, 
                                      name_of_annotator = "johndoe",
                                      print_overlap_img = True, 
                                      min_pos_dis:int = 3,
                                      cellprob_threshold: float = 0.5, 
                                      med_cell_area: float = 9.5, 
                                      ninety_five_perc_area: float = 15.0,
                                      cht_rot_df: Optional[pd.DataFrame] = None,
                                      rgb_to_grey: str = "stdgreyconv",
                                      aug_type: str = "original",
                                      ground_truth: str = "roi_dir",
                                      save_dir: str = "roi_dir",
                                      comp_ext: str = "_probs.npy",
                                      ):
    '''
    arg:
    roi_dir (str): path to file directory with .roi for images of interest 
    root_dir (str): path to file directory with _seg.npy for images of interest
    name_of_annotator: name of whoever did .roi annotations -- Konur is our gt atm
    print_overlap_img (bol): print images that overlay masks according to agreement
    min_pos_dis (flt): minimum distance between center-center and point to consider same cell
    cht_rot_df(pd.DateFrame): pd.DF w/ rows ['center_x', 'center_y', 'angle']
    return:
    roi_dir/inter_human_agreement_results/NAME.csv -- csv with results
    '''
    
    if not os.path.exists(roi_dir):
      roi_dir = os.path.expanduser(roi_dir)
    if not os.path.exists(root_dir):
      root_dir = os.path.expanduser(root_dir)
  
    assert ground_truth == "roi_dir" or ground_truth == "root_dir", f"ground_truth variable ({ground_truth}) must be roi_dir or root_dir"
    assert save_dir == "roi_dir" or save_dir == "root_dir", f"save_dir variable ({ground_truth}) must be roi_dir or root_dir"
   
    ## saving date of testing
    mdy = datetime.now().strftime("%m%d%Y")

    ## save path for summmary stats csv
    if save_dir == "roi_dir":
        int_hum_dir = os.path.join(roi_dir, "inter_human_agreement_results")
    elif save_dir == "root_dir":
        int_hum_dir = os.path.join(root_dir, "inter_human_agreement_results")

    if not os.path.exists(int_hum_dir):
        os.makedirs(int_hum_dir)
    root_basename = os.path.basename(root_dir)
    csv_name = (f"interagreement_{name_of_annotator}_{mdy}_{root_basename}.csv")
    csv_path = os.path.join(int_hum_dir, csv_name)
    
    ## directionary for all results
    results = {}
    
    roi_terms = os.listdir(roi_dir)
    
    ## for Blaser lab filenames -- take out when submit
    def find_alt_match(file, alt_dir):
        alt_dir_terms = os.listdir(alt_dir)
        roi_basename = file.replace(".roi", "")
        roi_list = roi_basename.split("_")
        well = None
        date = None
        for r in roi_list:
            if re.match(r"\d{8}", r):
                date = r
            elif re.fullmatch(r"[A-Z]\d{1,2}", r):
                well = r
        for fls in alt_dir_terms:
            fls_list = fls.split("_")
            if well in fls_list and date in fls_list and fls.endswith("_seg.npy"):
                return os.path.join(alt_dir, fls)

    ## over-write if no dataframe to compare to _seg.npy g-t labelled 
    if cht_rot_df is None:
        comp_ext = "_seg.npy"
        
    saved_imgs = set() 

    for file in roi_terms:
        file_path = os.path.join(roi_dir, file)
        if file.endswith('.roi'):
            npy_path = os.path.join(root_dir, file.replace(".roi", comp_ext))
            if not os.path.exists(npy_path):
                npy_path = find_alt_match(file, root_dir)
          
            if npy_path and os.path.exists(npy_path):
                npy_name = os.path.basename(npy_path)
                basename = npy_name.replace(comp_ext, "")
                cht_path = npy_path.replace(comp_ext, "_mask.png")
                img_path = npy_path.replace(comp_ext, ".png")
                if comp_ext == "_probs.npy": ## need to now take _probs.npy
                    assert os.path.exists(img_path), f"{img_path} path does not exist"
                    img_np = path_to_np_rgbconv(path=img_path, rgb_to_grey=rgb_to_grey, aug_type=aug_type)
                    y_probs = np.load(npy_path, allow_pickle=True)
                if os.path.exists(cht_path):
                    cht_binary_t = decode_image(cht_path, mode=ImageReadMode.GRAY)
                    cht_binary_np = (cht_binary_t > 0).cpu().numpy().astype(np.uint8)
                    cht_binary_np = cht_binary_np.squeeze(0) 

                    ## FPS after watershed here is cell_seg!!!!
                    cc_label_mask, watershed_mask, cell_seg = segment_cells_watershed_from_probs_rel(
                                                              img_np=img_np,
                                                              y_probs=y_probs,
                                                              cht_binary_np=cht_binary_np,
                                                              cell_prob=cellprob_threshold,
                                                              med_cell_area=med_cell_area,
                                                              ninety_five_perc_area=ninety_five_perc_area
                                                              )
                                                              
                else:
                    cell_seg = _load_seg_mask(npy_path)

                ## loading in .roi to readable format    
                roi_loaded = read_roi_file(file_path)
                roi_basename = os.path.basename(file_path)
                root_name = roi_basename.replace(".roi","")
                roi_data = roi_loaded[root_name]

                def xy_to_yx_rounded_clipped(xy, H, W):
                    xs = np.clip(np.rint(xy[:, 0]).astype(int), 0, W - 1)
                    ys = np.clip(np.rint(xy[:, 1]).astype(int), 0, H - 1)
                    return np.column_stack([ys, xs])  # (y,x)
                  
                H,W = np.shape(cell_seg)
                roi_pairs_xy = np.column_stack([roi_data['x'], roi_data['y']]).astype(np.float32)

                # optionally rotate rois to match skimage-rotated images
                if cht_rot_df is not None:
                    row_df = cht_rot_df.loc[cht_rot_df["root_name"] == root_name]
                    assert not row_df.empty, "Cannot Map ROIS due to empty ROI row"
                    yx_pairs = map_rois_full_to_canvas_simple(
                            roi_xy_full=roi_pairs_xy,
                            row=row_df.iloc[0]) 
                      ## ensure rois are still in dims
                    yx_pairs[:, 0] = np.clip(yx_pairs[:, 0], 0, H - 1) 
                    yx_pairs[:, 1] = np.clip(yx_pairs[:, 1], 0, W - 1)
                else:
                    yx_pairs = xy_to_yx_rounded_clipped(roi_pairs_xy, H, W)

                np_roi_pairs = [tuple(yx) for yx in yx_pairs]  # (y,x)

                ## find overlap
                seen_labels = set()
                matched_cell_indices, notperf_cell_indices, notperf_roi_pairs = [], [], []
                
                for y, x in np_roi_pairs:
                    lab = cell_seg[y, x]
                    if lab != 0 and lab not in seen_labels:
                        matched_cell_indices.append(lab)
                        seen_labels.add(lab)
                    else:
                        notperf_roi_pairs.append((y, x))                
                ## find cells that do not have .roi points inside
                uniq = np.unique(cell_seg)
                uniq_cells = uniq[uniq != 0]  
                
                notperf_cell_indices = uniq_cells[np.isin(uniq_cells, matched_cell_indices, invert=True)]
                
                ## use hungarian to match -- minimize far distances
                used_cells, used_rois = match_cells_to_rois_hungarian(
                    cell_seg, notperf_cell_indices, notperf_roi_pairs, min_pos_dis
                )

                ## our actual not matches
                nomatch_cell_indices = [cell for cell in notperf_cell_indices if cell not in used_cells]
                nomatch_roi_pairs = [roi for roi in notperf_roi_pairs if roi not in used_rois]

                ### need to match sure that there is no inersection of these two sets
                assert len(set(matched_cell_indices).intersection(set(used_cells))) == 0

                ## calculate summary stats
                count_first_annotator = len(np.unique(cell_seg)) - 1 ##-1 for no 0
                count_second_annotator = len(np_roi_pairs)
                tp = len(matched_cell_indices) + len(used_cells)
    
                if ground_truth == "root_dir":
                    fp = len(nomatch_roi_pairs)
                    fn = len(nomatch_cell_indices)  ## no such thing as tn
                elif ground_truth == "roi_dir":
                    fp = len(nomatch_cell_indices)
                    fn = len(nomatch_roi_pairs)  ## no such thing as tn

                precision = tp / (tp + fp) if (tp+fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                iou = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
                results[root_name] = {
                        'count_first_annotator': count_first_annotator,
                        'count_second_annotator': count_second_annotator,
                        'nomatch_roi_pairs': nomatch_roi_pairs,
                        'nomatch_cell_indices': nomatch_cell_indices,
                        'tp': tp,
                        'fp': fp,
                        'fn': fn,
                        'precision': precision, 
                        'recall': recall,
                        'f1': f1, 
                        'iou': iou
                    }
                    
                if print_overlap_img:
                    out_png = os.path.join(int_hum_dir, f"{root_name}_oly.png")
                    # Save ONCE per root_name (or skip if file already exists)
                    if (root_name in saved_imgs) or os.path.exists(out_png):
                        continue
                      
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    from matplotlib.colors import ListedColormap

                    img_png = os.path.join(root_dir, f"{basename}.png")
                    img_tif = os.path.join(root_dir, f"{basename}.tif")
                
                    # Load image; ensure we close PIL handles
                    np_img = None
                    if os.path.exists(img_tif):
                        with Image.open(img_tif) as load_img:
                            np_img = np.asarray(load_img)
                    elif os.path.exists(img_png):
                        with Image.open(img_png) as load_img:
                            np_img = np.asarray(load_img)
                    else:
                        # fallback: make a 3-channel black background matching label HxW
                        H, W = cell_seg.shape[:2]
                        np_img = np.zeros((H, W, 3), dtype=np.uint8)
                
                    # Compute bbox from labels
                    ys, xs = np.where(cell_seg > 0)
                    if ys.size > 0:
                        minr, maxr = ys.min(), ys.max()
                        minc, maxc = xs.min(), xs.max()
                    else:
                        minr = minc = 0
                        maxr, maxc = cell_seg.shape[0] - 1, cell_seg.shape[1] - 1
                
                    # Expand bbox to include unmatched ROI points (if any)
                    crop_ok = (minr is not None) and (maxr is not None) and (minc is not None) and (maxc is not None)
                    if nomatch_roi_pairs:
                        # nomatch pairs are (y,x); convert for convenience
                        y_u = np.fromiter((y for y, _ in nomatch_roi_pairs), dtype=int)
                        x_u = np.fromiter((x for _, x in nomatch_roi_pairs), dtype=int)
                        if crop_ok:
                            minr = min(minr, int(np.min(y_u)))
                            minc = min(minc, int(np.min(x_u)))
                            maxr = max(maxr, int(np.max(y_u)))
                            maxc = max(maxc, int(np.max(x_u)))
                
                    # Clamp bbox to image bounds (slicing uses max exclusive, so +1)
                    H, W = cell_seg.shape[:2]
                    minr = int(np.clip(minr, 0, H - 1))
                    maxr = int(np.clip(maxr, 0, H - 1))
                    minc = int(np.clip(minc, 0, W - 1))
                    maxc = int(np.clip(maxc, 0, W - 1))
                
                    # Build overlay: 0=transparent, 1=matched (green), 2=unmatched cells (cyan)
                    overlay = np.zeros((H, W), dtype=np.uint8)
                    for i in matched_cell_indices:
                        overlay[cell_seg == i] = 1
                    for j in nomatch_cell_indices:
                        overlay[cell_seg == j] = 2
                
                    transparent_cmap = ListedColormap([
                        [0, 0, 0, 0],                 # 0: transparent
                        [0.05769, 0.98076, 0.30769, 1],  # 1: neon green
                        [0.0, 1.0, 1.0, 1.0],         # 2: cyan
                    ])
                
                    # Slice images to bbox (add +1 to include max index)
                    rr1, rr2 = minr, maxr + 1
                    cc1, cc2 = minc, maxc + 1
                    img_to_show = np_img[rr1:rr2, cc1:cc2] if np_img.ndim == 3 else np_img[rr1:rr2, cc1:cc2]
                    ovl_to_show = overlay[rr1:rr2, cc1:cc2]
                
                    fig, ax = plt.subplots(figsize=(10, 10))
                
                    # Show base image
                    ax.imshow(img_to_show)
                
                    # Overlay labels with transparency
                    ax.imshow(ovl_to_show, cmap=transparent_cmap, alpha=0.7)
                
                    # Plot unmatched ROI points (shift to crop coords)
                    handles = []
                    if nomatch_roi_pairs:
                        x_u_crop = x_u - cc1
                        y_u_crop = y_u - rr1
                        scat = ax.scatter(x_u_crop, y_u_crop, c='magenta', s=3, label='Unmatched ROIs')
                        handles.append(scat)
                
                    # Only add legend if something is labeled
                    if handles:
                        ax.legend(handles=handles, loc='upper right', frameon=True, fontsize=8)
                
                    ax.axis('off')
                    plt.tight_layout()
                    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.0)
                    plt.close(fig)
                    saved_imgs.add(root_name)

    rows = []
    ## initial counts 
    total_tp = total_fp = total_fn = total_count_one = total_count_two = 0
    for root_name, data in results.items():
        ## for summary row 
        total_tp += data['tp']
        total_fp += data['fp']
        total_fn += data['fn']
        total_count_one += data['count_first_annotator']
        total_count_two += data['count_second_annotator']
        
        row = {
              'root_name': root_name,
              'count_first_annotator': data['count_first_annotator'],
              'count_second_annotator': data['count_second_annotator'],
              'nomatch_roi_pairs': str(data['nomatch_roi_pairs']),
              'nomatch_cell_indices': str(data['nomatch_cell_indices']),
              'tp': data['tp'],
              'fp': data['fp'],
              'fn': data['fn'],
              'precision': data['precision'], 
              'recall': data['recall'],
              'f1': data['f1'], 
              'iou': data['iou']
                }
        rows.append(row)
            
    ## summary stats  
    summary_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    summary_recall= total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    summary_f1  = (2 * summary_precision * summary_recall) / (summary_precision + summary_recall) if (summary_precision + summary_recall) > 0 else 0
    summary_iou = (2 * total_tp) / (2 * total_tp + total_fp + total_fn) if (2 * total_tp + total_fp + total_fn) > 0 else 0
    summary_count_one = total_count_one / len(rows)
    summary_count_two = total_count_two / len(rows)
    print(f"Annotator 1 - Avg # of Cells : {summary_count_one:.2f}")
    print(f"Annotator 2 - Avg # of Cells : {summary_count_two:.2f}")
    print(f"Average Precision: {summary_precision:.2f}")
    print(f"Average Recall: {summary_recall:.2f}")
    print(f"Average F1: {summary_f1:.2f}")
    print(f"Average IOU: {summary_iou:.2f}")  
    
    summary_row = {
    'root_name': 'summary',
    'count_first_annotator': summary_count_one,
    'count_sec_annotator': summary_count_two,
    'matched_cell_ids': '',
    'unmatched_points': '',
    'unmatched_cell_ids': '',
    'tp': total_tp,
    'fp': total_fp,
    'fn': total_fn,
    'precision': summary_precision, 
    'recall': summary_recall,
    'f1': summary_f1, 
    'iou': summary_iou
    }
    ## saving summary stats as last row!
    rows.append(summary_row)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

def euclidean_dist(point, centroids):
    dist = np.sqrt(np.sum((point - centroids) ** 2, axis=1))
    return dist

def strip_trailing_image_ext(name_root: str) -> str:
    """Drop a trailing image extension from a normalized mask root name."""
    out = name_root
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".nd2"):
        if out.lower().endswith(ext):
            out = out[:-len(ext)]
            break
    return out


def seg_counts_df_from_dir(
    seg_dir: Union[str, Path],
    *,
    seg_suffix: str = "_seg.npy",
    recursive: bool = False,
    debug: bool = False,
) -> pd.DataFrame:
    """
    Count non-zero instance labels in full-image ``*_seg.npy`` masks.

    This is useful when stitched/cropped masks lost full-image ground-truth
    objects: pass the returned DataFrame into
    ``compute_annot_agreement_two_seg_dirs(..., count_correction_target="first_fn")``
    when the first compared directory is ground truth so missing full-image GT
    objects are added as false negatives.
    """
    seg_dir = Path(seg_dir).expanduser().resolve()
    if not seg_dir.is_dir():
        raise FileNotFoundError(f"seg_dir does not exist: {seg_dir}")
    if not seg_suffix.endswith(".npy"):
        raise ValueError("seg_suffix must end with '.npy'.")

    globber = seg_dir.rglob if recursive else seg_dir.glob
    seg_paths = sorted(globber(f"*{seg_suffix}"))
    if debug:
        print(
            f"[seg_counts_df_from_dir] dir={seg_dir} suffix={seg_suffix} "
            f"recursive={recursive} files={len(seg_paths)}"
        )
        for example in seg_paths[:10]:
            print(f"[seg_counts_df_from_dir] example={example.name}")
    if not seg_paths:
        raise FileNotFoundError(f"No *{seg_suffix} files found in {seg_dir}")

    rows = []
    for seg_path in seg_paths:
        root_name = seg_path.name[: -len(seg_suffix)]
        root_name = strip_trailing_image_ext(root_name)
        seg = _load_seg_mask(seg_path)
        count = int(max(len(np.unique(seg)) - 1, 0))
        rows.append(
            {
                "root_name": root_name,
                "file": str(seg_path),
                "count_first_annotator": count,
                "count_second_annotator": count,
                "cell_count": count,
            }
        )

    df = pd.DataFrame(rows)
    if debug:
        print(
            "[seg_counts_df_from_dir] count summary: "
            f"min={df['cell_count'].min()} max={df['cell_count'].max()} "
            f"mean={df['cell_count'].mean():.2f}"
        )
        print(df[["root_name", "cell_count"]].head(10).to_string(index=False))
    return df


def compare_stitched_inst_seg_with_full_gt_counts(
    *,
    stitched_dir: Union[str, Path],
    full_gt_seg_dir: Union[str, Path],
    save_dir: Optional[Union[str, Path]] = None,
    img_type: str = "stitched",
    threshold: float = 0.5,
    full_gt_suffix: str = "_seg.npy",
    first_suffix: str = "_inst.npy",
    second_suffix: str = "_seg.npy",
    save_overlap_img: bool = False,
    full_gt_recursive: bool = False,
    debug: bool = False,
) -> pd.DataFrame:
    """
    Re-run stitched ``*_inst.npy`` vs stitched ``*_seg.npy`` agreement and
    correct FN counts from full-image GT ``*_seg.npy`` masks.

    No model inference or stitching is performed; this only reads existing
    stitched masks plus full-image GT masks and writes a corrected CSV.
    """
    stitched_dir = Path(stitched_dir).expanduser().resolve()
    if save_dir is None:
        save_dir = stitched_dir

    full_gt_counts_df = seg_counts_df_from_dir(
        full_gt_seg_dir,
        seg_suffix=full_gt_suffix,
        recursive=full_gt_recursive,
        debug=debug,
    )
    return compute_annot_agreement_two_seg_dirs(
        first_root_dir=stitched_dir,
        second_root_dir=stitched_dir,
        save_dir=save_dir,
        img_type=img_type,
        first_annotator_name="seg_gt",
        second_annotator_name="inst_pred",
        threshold=float(threshold),
        first_suffix=second_suffix,
        second_suffix=first_suffix,
        save_overlap_img=bool(save_overlap_img),
        external_counts_df=full_gt_counts_df,
        external_count_root_col="root_name",
        external_count_col="count_first_annotator",
        count_correction_target="first_fn",
        debug=debug,
    )
    
def compute_annot_agreement_two_seg_dirs(
    first_root_dir: Union[str, Path],
    second_root_dir: Union[str, Path],
    save_dir: Union[str, Path],
    img_type: str,
    first_annotator_name: str = "first_annotator",
    second_annotator_name: str = "second_annotator",
    threshold: float = 0.5,
    first_suffix: str = "_seg.npy",
    second_suffix: str = "_seg.npy",
    second_prefix: str = "",
    save_overlap_img: bool = False,
    external_counts_df: Optional[pd.DataFrame] = None,
    external_count_root_col: Optional[str] = None,
    external_count_col: Optional[str] = None,
    count_correction_target: str = "first_fp",
    debug: bool = True,
    ):
    """
    Compute inter-annotator agreement from two directories of ``*_seg.npy`` files.

    Unlike ROI-vs-mask agreement, this compares instance masks directly using the
    same AP/TP/FP/FN metric routine used by ``compare_instance_seg`` (via
    ``average_precision``) while preserving the same first/second annotator count
    readout fields.
      - Files are collected by suffix (``first_suffix`` / ``second_suffix``).
      - Matching root names can be normalized by dropping ``first_prefix`` from
        first-root filenames.
      - If a first-root filename root ends with a common image extension
        (e.g., ``.png``, ``.jpg``), that trailing extension is removed before
        matching.
      - ``external_counts_df`` can be supplied to correct metrics when the
        stitched crop lost cells/CHTs that were counted on the full image.
        Use ``count_correction_target="first_fp"`` to treat missing first
        annotator objects as extra false positives, or ``"second_fn"`` to
        treat missing second annotator objects as extra false negatives.
    """
    first_root_dir = Path(first_root_dir).expanduser()
    second_root_dir = Path(second_root_dir).expanduser()
    save_dir = Path(save_dir).expanduser()
    
    assert first_root_dir.is_dir(), f"first_root_dir must be an existing directory: {first_root_dir}"
    assert second_root_dir.is_dir(), f"second_root_dir must be an existing directory: {second_root_dir}"
    
    save_dir.mkdir(parents=True, exist_ok=True)

    assert os.path.exists(save_dir), (f"save_dir variable ({save_dir}) must exist"
    )

    if not first_suffix.endswith(".npy") or not second_suffix.endswith(".npy"):
        raise ValueError("first_suffix and second_suffix must end with '.npy'.")

    valid_count_correction_targets = {"first_fp", "first_fn", "second_fp", "second_fn", "none"}
    if count_correction_target not in valid_count_correction_targets:
        raise ValueError(
            "count_correction_target must be one of "
            f"{sorted(valid_count_correction_targets)}."
        )

    def _pick_existing_col(df: pd.DataFrame, requested: Optional[str], candidates: list[str], purpose: str) -> str:
        if requested is not None:
            if requested not in df.columns:
                raise KeyError(f"{purpose} column not found in external_counts_df: {requested}")
            return requested
        for col in candidates:
            if col in df.columns:
                return col
        raise KeyError(
            f"Could not infer {purpose} column in external_counts_df. "
            f"Tried: {candidates}. Available columns: {list(df.columns)}"
        )

    def _normalize_root_token(token: str) -> str:
        """Normalize one filename/root token to the image root used for matching."""
        root = str(token).strip()
        if not root:
            return ""
        root = strip_trailing_image_ext(root)
        for suffix in (first_suffix, second_suffix, "_seg.npy", "_inst.npy", "_mask.npy"):
            if suffix and root.lower().endswith(suffix.lower()):
                root = root[: -len(suffix)]
                root = strip_trailing_image_ext(root)
                break
        for suffix in ("_seg", "_inst", "_mask"):
            if root.lower().endswith(suffix):
                root = root[: -len(suffix)]
                root = strip_trailing_image_ext(root)
                break
        return root

    def _external_root_aliases(value: object) -> list[str]:
        """Return robust aliases for matching external count rows to stitched roots."""
        if pd.isna(value):
            return []

        raw = str(value).strip()
        if not raw:
            return []

        tokens = [raw]
        path_name = Path(raw).name
        if path_name and path_name != raw:
            tokens.append(path_name)

        expanded_tokens: list[str] = []
        for token in tokens:
            expanded_tokens.append(token)
            lower = token.lower()
            if lower.endswith(".npy"):
                expanded_tokens.append(token[:-4])
            else:
                stem = Path(token).stem
                if stem and stem != token:
                    expanded_tokens.append(stem)

        aliases: list[str] = []
        seen: set[str] = set()
        for token in expanded_tokens:
            alias = _normalize_root_token(token)
            if alias and alias not in seen:
                aliases.append(alias)
                seen.add(alias)
        return aliases

    external_count_lookup: dict[str, int] = {}
    external_root_column = None
    external_count_column = None
    if external_counts_df is not None and count_correction_target != "none":
        external_counts_df = external_counts_df.copy()
        external_root_column = _pick_existing_col(
            external_counts_df,
            external_count_root_col,
            ["root_name", "stem", "file", "image", "img", "image_path", "path"],
            "root/name",
        )
        count_candidates = (
            ["count_first_annotator", "cell_count", "count", "n_cells", "num_cells", "n_true", "true_count", "n_pred", "pred_count"]
            if count_correction_target.startswith("first_")
            else ["count_second_annotator", "cell_count", "count", "n_cells", "num_cells", "n_pred", "pred_count", "n_true", "true_count"]
        )
        external_count_column = _pick_existing_col(
            external_counts_df,
            external_count_col,
            count_candidates,
            "count",
        )
        for _, ext_row in external_counts_df.iterrows():
            roots = _external_root_aliases(ext_row[external_root_column])
            if not roots:
                continue
            count_val = ext_row[external_count_column]              
            if pd.isna(count_val):
                continue
            count_int = int(round(float(count_val)))
            for root in roots:
                external_count_lookup[root] = count_int

    def _collect_files(root_dir: Path, suffix: str, prefix_to_strip: str = "") -> dict[str, str]:
        out: dict[str, str] = {}
        for f in os.listdir(str(root_dir)):
            if not f.endswith(suffix):
                continue

            root_name = f[: -len(suffix)]
            if prefix_to_strip and root_name.startswith(prefix_to_strip):
                root_name = root_name[len(prefix_to_strip):]
            root_name = strip_trailing_image_ext(root_name)
            out[root_name] = os.path.join(str(root_dir), f)
        return out

    first_files = _collect_files(
        root_dir=first_root_dir,
        suffix=first_suffix
    )
    second_files = _collect_files(
        root_dir=second_root_dir,
        suffix=second_suffix,
        prefix_to_strip=second_prefix,
    )

    shared_roots = sorted(set(first_files).intersection(second_files))
    print(f"{len(shared_roots)} Shared files")
    if debug:
        print(
            f"[compute_annot_agreement_two_seg_dirs] first_suffix={first_suffix} "
            f"first_files={len(first_files)} second_suffix={second_suffix} "
            f"second_files={len(second_files)} shared={len(shared_roots)}"
        )
        print(f"[compute_annot_agreement_two_seg_dirs] first roots examples={list(first_files)[:10]}")
        print(f"[compute_annot_agreement_two_seg_dirs] second roots examples={list(second_files)[:10]}")
        if external_count_lookup:
            missing_external = [
                r for r in shared_roots
                if not any(alias in external_count_lookup for alias in _external_root_aliases(r))
            ]
            print(
                f"[compute_annot_agreement_two_seg_dirs] external root misses="
                f"{len(missing_external)}/{len(shared_roots)} examples={missing_external[:10]}"
            )
            print(
                "[compute_annot_agreement_two_seg_dirs] external root examples="
                f"{list(external_count_lookup)[:10]}"
            )
            
    if not shared_roots:
        raise ValueError("No overlapping *_seg.npy basenames found between the two directories.")

    mdy = datetime.now().strftime("%m%d%Y")
    csv_name = (
        f"{img_type}_interagreement_{first_annotator_name}_vs_{second_annotator_name}_{mdy}.csv"
    )
    csv_path = os.path.join(save_dir, csv_name)
    
    rows = []
    total_tp = total_fp = total_fn = 0.0
    total_count_one = total_count_two = 0

    for root_name in shared_roots:
        first_seg = _load_seg_mask(first_files[root_name])
        second_seg = _load_seg_mask(second_files[root_name])

        if first_seg.shape != second_seg.shape:
            raise ValueError(
                f"Shape mismatch for {root_name}: "
                f"{first_seg.shape} (first) vs {second_seg.shape} (second)"
            )

        is_perfect = bool(np.array_equal(first_seg, second_seg))
        if is_perfect and not external_count_lookup:
            print(f"ERROR: perfect pixel-to-pixel match detected for file '{root_name}'")
            continue

        ap_vals = average_precision(first_seg, second_seg, threshold=threshold)
        ap, tp, fp, fn = (float(np.ravel(val)[0]) for val in ap_vals)
        count_first_annotator = int(len(np.unique(first_seg)) - 1)
        count_second_annotator = int(len(np.unique(second_seg)) - 1)

        external_count = np.nan
        external_count_matched_root = ""
        missing_count_correction = 0
        if external_count_lookup:
            lookup_roots = _external_root_aliases(root_name)
            for lookup_root in lookup_roots:
                if lookup_root in external_count_lookup:
                    external_count = external_count_lookup[lookup_root]
                    external_count_matched_root = lookup_root
                    break

            if pd.isna(external_count):
                fuzzy_matches = [
                    ext_root
                    for ext_root in external_count_lookup
                    if root_name.endswith(ext_root) or ext_root.endswith(root_name)
                ]
                if len(fuzzy_matches) == 1:
                    external_count_matched_root = fuzzy_matches[0]
                    external_count = external_count_lookup[external_count_matched_root]

            if not pd.isna(external_count):
                if count_correction_target.startswith("first_"):
                    missing_count_correction = max(0, int(external_count) - count_first_annotator)
                    count_first_annotator += missing_count_correction
                elif count_correction_target.startswith("second_"):
                    missing_count_correction = max(0, int(external_count) - count_second_annotator)
                    count_second_annotator += missing_count_correction

                if count_correction_target.endswith("_fp"):
                    fp += float(missing_count_correction)
                elif count_correction_target.endswith("_fn"):
                    fn += float(missing_count_correction)

        ap = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        iou = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

        row = {
            "root_name": root_name,
            "first_annotator_name": first_annotator_name,
            "second_annotator_name": second_annotator_name,
            "count_first_annotator": count_first_annotator,
            "count_second_annotator": count_second_annotator,
            "threshold": float(threshold),
            "ap": ap,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
        }
        if external_count_lookup:
            row.update(
                {
                    "external_count": external_count,
                    "external_count_root_col": external_root_column,
                    "external_count_col": external_count_column,
                    "external_count_matched_root": external_count_matched_root,
                    "count_correction_target": count_correction_target,
                    "missing_count_correction": missing_count_correction,
                }
            )
        rows.append(row)

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_count_one += count_first_annotator
        total_count_two += count_second_annotator
        
        if save_overlap_img:
            bg_path = first_root_dir / f"{root_name}.png"
            bg_img = str(bg_path) if bg_path.exists() else None
            # Save both visualization styles when overlap images are requested.
            for roi_style in ("bbox", "outline"):
                map_tp_fp_fn(
                    gt_masks=first_seg,
                    pred_masks=second_seg,
                    iou_threshold=float(threshold),
                    roi_style=roi_style,
                    background=bg_img,
                    save_path=str(second_root_dir / f"{root_name}_overlap_{roi_style}.png"),
                )

    summary_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    summary_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    summary_f1 = (
        (2 * summary_precision * summary_recall) / (summary_precision + summary_recall)
        if (summary_precision + summary_recall) > 0
        else 0.0
    )
    summary_iou = (2 * total_tp) / (2 * total_tp + total_fp + total_fn) if (2 * total_tp + total_fp + total_fn) > 0 else 0.0

    rows.append(
        {
            "root_name": "summary",
            "first_annotator_name": first_annotator_name,
            "second_annotator_name": second_annotator_name,
            "count_first_annotator": total_count_one / len(shared_roots),
            "count_second_annotator": total_count_two / len(shared_roots),
            "threshold": float(threshold),
            "ap": np.nan,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": summary_precision,
            "recall": summary_recall,
            "f1": summary_f1,
            "iou": summary_iou,
            **(
                {
                    "external_count": np.nan,
                    "external_count_root_col": external_root_column,
                    "external_count_col": external_count_column,
                    "external_count_matched_root": "",
                    "count_correction_target": count_correction_target,
                    "missing_count_correction": sum(
                        float(r.get("missing_count_correction", 0.0)) for r in rows
                    ),
                }
                if external_count_lookup
                else {}
            ),
            }
    )

    df = pd.DataFrame(rows)
    if external_count_lookup and "missing_count_correction" in df.columns:
        non_summary = df[df["root_name"] != "summary"]
        matched = int(non_summary["external_count"].notna().sum())
        corrected = float(non_summary["missing_count_correction"].sum())
        print(
            f"External count correction matched {matched}/{len(non_summary)} shared roots; "
            f"added {corrected:g} total {count_correction_target.split('_')[-1].upper()} corrections."
        )    
    df.to_csv(csv_path, index=False)
    print(f"Saved annotator agreement CSV to: {csv_path}")    
    return df
