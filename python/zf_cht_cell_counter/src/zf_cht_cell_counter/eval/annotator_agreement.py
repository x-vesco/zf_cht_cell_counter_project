import os
import re
import math
import random
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from PIL import Image

from torchvision.io import decode_image, ImageReadMode

from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from skimage.measure import regionprops
from skimage.segmentation import relabel_sequential
from skimage.feature import peak_local_max

from statistics import stdev

# For reading ImageJ .roi files
from read_roi import read_roi_file

from zf_cht_cell_counter.CHANGEME  import path_to_np_rgbconv
from zf_cht_cell_counter.CHANGEME import segment_cells_watershed_from_probs_rel, average_precision, calc_med_cell_p95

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
import random
import numpy as np
xs, ys = [], []
for _ in range(0, 1000, 1):
    x = random.uniform(0,1000)
    y = random.uniform(0,1000)
    xs.append(x)
    ys.append(y)
roi_pairs_np = np.column_stack([xs, ys])

def rotate_points_like_skimage(pts_xy: np.ndarray, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    """
    Rotate (x,y) points around (cx,cy) so they align with skimage.rotate(img, angle_deg, center=(cx,cy)).
    Note: image coords have y pointing down, so we use -angle here.
    """
    pts = np.asarray(pts_xy, dtype=np.float32)
    th = -math.radians(angle_deg)  ## CCW rotation https://scikit-image.org/docs/0.23.x/api/skimage.transform.html#skimage.transform.rotate
    c, s = math.cos(th), math.sin(th)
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
                                      simp_npy: bool = False, 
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
                                      comp_ext: str = "_probs.npy"):
    '''
    arg:
    roi_dir (str): path to file directory with .roi for images of interest 
    root_dir (str): path to file directory with _seg.npy for images of interest
    simp_npy (bol): if TRUE, _seg.npy file is not directory.item()
    name_of_annotator: name of whoever did .roi annotations -- Konur is our gt atm
    print_overlap_img (bol): print images that overlay masks according to agreement
    min_pos_dis (flt): minimum distance between center-center and point to consider same cell
    cht_rot_df(pd.DateFrame): pd.DF w/ rows ['center_x', 'center_y', 'angle']
    return:
    roi_dir/inter_human_agreement_results/NAME.csv -- csv with results
    '''
    from read_roi import read_roi_file
    import numpy as np
    from datetime import datetime
    import pandas as pd
    from math import sqrt
    import re
    import random
    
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
                    cell_seg = np.load(npy_path, allow_pickle=True)
                    if not simp_npy:
                      cell_seg = cell_seg.item()
                      cell_seg = cell_seg["masks"]
                    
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
                
                    from PIL import Image
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    from matplotlib.colors import ListedColormap
                    import numpy as np
                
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

def fps_split(region, med_cell_area, full_mask, start_index = 1, niter = 20):
    '''
    args:
    region: from regionprops -- should be one cell label w/ uniq integer
    med_cell_area:  for training: mean cell size of batch from ground truth
                     for testing: take from training batch
    start_index: index used in cell labelling
    full_mask (np.array): 0 like array of CC array
    niter (int): number of iterations of fps to find most "even" split of region
                - needed because fps starts w/ random seed
    returns:
      full_mask but w/ relabelled area at region label
    '''
    best_mask = None
    best_score = np.inf
    n_pos_cell = max(1, round(region.area / med_cell_area))
    coords = region.coords
    for itr in range(niter+1):
        fps = [coords[np.random.choice(len(coords))]]
        for _ in range(1, n_pos_cell):
            dists = cdist(coords, np.array(fps))
            min_dists = np.min(dists, axis=1)
            next_pt = coords[np.argmax(min_dists)]
            fps.append(next_pt)
            
        dists_all = cdist(coords, fps)
        nearest = np.argmin(dists_all, axis=1)
        ## finding those with less variance b/w proportions
        score = np.std(np.bincount(nearest, minlength = n_pos_cell))
        if score < best_score:
            best_score = score
            best_mask = nearest.copy()
    ## relabelling based on start_index
    for i, pt in enumerate(coords):
        full_mask[pt[0], pt[1]] = best_mask[i] + start_index
    ## need idx for next cells         
    return start_index + n_pos_cell, n_pos_cell 

def fps_whole_one_img(wshd_mask, 
                      img_np,
                      med_cell_area, 
                      ninety_five_perc_area,
                      niter = 20):
    '''
    args:
    wshd_mask: watershed mask from compute_instance
    med_cell_area (flt):  for training: mean cell size of batch from ground truth
                     for testing: take from training batch
    ninety_five_perc_area (flt):  same as above but 95th percentile of cell area  
    niter (int): number of iterations of fps to find most "even" split of region
                - needed because fps starts w/ random seed point
    returns:
      full_mask but w/ relabelled area at region label
    '''
    start_index = 1    
    wshd_mask_binary = (wshd_mask > 0).astype('int')
    props_wshd = regionprops(wshd_mask)
    after_fps_mask = np.zeros(wshd_mask_binary.shape, dtype=int)
    for p in props_wshd:
        minr, minc, maxr, maxc = p.bbox
        img_local = img_np[minr:maxr, minc:maxc]
        mask = np.zeros_like(img_local, dtype=bool)
        coords_shift = p.coords - np.array([minr, minc])
        mask[tuple(coords_shift.T)] = True
        peaks = peak_local_max(
            img_local,
            labels=mask.astype(np.uint8),
        )
        peak_count = peaks.shape[0]
        
        cond_mid = (2*med_cell_area < p.area < 50*med_cell_area) and (peak_count > 1)
        cond_large = (2.5*med_cell_area < p.area < 50*med_cell_area)
        
        if p.area > ninety_five_perc_area and (cond_mid or cond_large):
            start_index, n_pos_cell = fps_split(region = p, 
                                                full_mask = after_fps_mask, 
                                                med_cell_area = med_cell_area, 
                                                start_index = start_index, 
                                                niter = niter)
        else:
            for pt in p.coords: ## just relabelling to create unique labels
                after_fps_mask[pt[0], pt[1]] = start_index
            start_index += 1
    
    after_fps_mask, fw, inv = relabel_sequential(after_fps_mask)
    return after_fps_mask        

def is_instance_labeled(arr: np.ndarray, sample_cap: int = 1000) -> bool:
    """
    returns True if `arr` looks like an instance label image (0, 1,...N)
    accepts:
      - all zeros (empty label image)
      - binary {0,1}
      - multi-instance {0..N, N >= 2}
    """
    if arr is None:
        return False
    # integer or boolean arrays
    if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        return True  
    # float arrays that might hold integer-like labels
    if np.issubdtype(arr.dtype, np.floating):
        return False
    
    ## deafult is not instance
    return False  

def check_sigmoid(x, threshold: float = 0.95):
    """
    Apply sigmoid only if x does NOT already look like probabilities.

    - If x is integer/bool: return as-is.
    - If x is float and all finite and in [0,1]:
        - If it looks like a *mask* (mostly exactly 0/1), return as-is.
        - Else if enough values are strictly inside (0.01,0.99), assume already sigmoid and return.
    - Otherwise apply sigmoid.
    """
    if isinstance(x, torch.Tensor):
        if x.dtype in (torch.bool, torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            return x

        # sigmoid for all non-finite
        if not torch.isfinite(x).all():
            return torch.sigmoid(x)

        in_range = (x >= 0) & (x <= 1)
        if torch.all(in_range):
            # checking if binary mask
            prop_binary = ((x == 0) | (x == 1)).float().mean()
            if prop_binary > 0.98:
                return x

            prop_midrange = ((x > 0.01) & (x < 0.99)).float().mean()
            if prop_midrange > threshold:
                return x

        return torch.sigmoid(x)

    elif isinstance(x, np.ndarray):
        # integer/bool arrays: leave alone
        if np.issubdtype(x.dtype, np.integer) or x.dtype == np.bool_:
            return x

        # only should be float arrays if need transformation
        if not np.issubdtype(x.dtype, np.floating):
            return x

        if not np.isfinite(x).all():
            return 1.0 / (1.0 + np.exp(-x))

        in_range = (x >= 0) & (x <= 1)
        if np.all(in_range):
            prop_binary = np.mean((x == 0) | (x == 1))
            if prop_binary > 0.98:
                return x

            prop_midrange = np.mean((x > 0.01) & (x < 0.99))
            if prop_midrange > threshold:
                return x

        # sigmoid (simple; can swap for stable sigmoid if needed)
        return 1.0 / (1.0 + np.exp(-x))

    else:
        raise TypeError("Input must be a torch.Tensor or numpy.ndarray")

def randomized_label_map(label_image: np.ndarray, seed: int = 42):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    import numpy as np

    """
    Remap each non-zero label in `label_image` to a unique random value in [0, 1).
    Zeros remain zeros.
    """
    unique_labels = np.unique(label_image)
    labels_to_shuffle = unique_labels[unique_labels != 0]

    rng = np.random.default_rng(seed)
    # changed: sample floats in [0,1) no 255 limit
    new_values = rng.random(len(labels_to_shuffle))

    # changed: map to floats (and background to 0.0)
    label_remap = {0: 0.0}
    label_remap.update(zip(labels_to_shuffle.tolist(), new_values.tolist()))

    # changed: produce float array directly (no uint8, no /255)
    remapped_flt = np.vectorize(label_remap.get, otypes=[float])(label_image)

    cmap = plt.get_cmap("nipy_spectral")
    remapped_color = cmap(remapped_flt)

    remapped_255 = (remapped_color[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(remapped_255, mode="RGB")
  
## function for instance segmenation approaches 
def compare_instance_seg(y_pred, 
                         img, 
                         mask, 
                         image_path, 
                         cht_binary, 
                         thresholds, 
                         epoch, 
                         train_test,
                         cellprob_thresholds: list  = [0.5],
                         med_cell_area: float = 9, 
                         ninety_five_perc_area: float = 14, 
                         rgb_to_grey: str = "stdgreyconv",
                         save_prob_maps = False,
                         save_fps_dir = None):
    '''
    Args:
        y_pred (): binary segmentation probability map
        img (tensor): the original image 
        mask (tensor): ground-truth HSPC segmentation
        image_path (str): image's filepath
        cht_binary (): binary 1=cht, 0=bg
        thresholds (list of ints): I.O.U >= thresholds for metrics (ap, tp, fn, fp)
        epoch (int): epoch in training loop
        train_test (str): training or testing loop
        med_cell_area (flt): mean size of cells 
                              for training: calculated from true masks 
                              for testing:  taken from batch calculation
        ninety_five_perc_area (flt): 95th percentile in cell size
        save_prob_maps (bol): save probability maps of model
        save_fps_dir (str): directory to save images of instance segementation procured 
                            through CC and FPS proccesses
    Output:
        metrics_df (): metrics (ap, tp, fn, fp) in df by threshold and instance seg approach
            3 approaches: 1. cellpose compute_masks, 2. connected components, 3. cc + watershed formula
    '''
    all_metrics = [] ## where all dictionaries will be appended to
    cell_areas = [] ## all cell areas
    if mask is not None and med_cell_area is None and ninety_five_perc_area is None:
        med_cell_area, ninety_five_perc_area = calc_med_cell_p95(mask=mask,
                                                                 med_cell_area=med_cell_area,
                                                                 ninety_five_perc_area=ninety_five_perc_area)

    # iteration
    if mask is not None and cht_binary is not None:
        iterator = zip(y_pred, img, mask, image_path, cht_binary)

    elif mask is None and cht_binary is not None:    
          iterator = zip(y_pred, img, image_path, cht_binary)
    else:
        iterator = zip(y_pred, img, image_path)
        
    
    # iterate
    for items in iterator:
        if mask is not None and cht_binary is not None:
            ypd, ig, mk, im_pth, cht_bin = items
        elif mask is None and cht_binary is not None:    
            ypd, ig, im_pth, cht_bin = items
            mk = None
        else:
            ypd, ig, im_pth = items
            mk = None
            cht_bin = None          
        ## img/mask vars must be np.arrays
        img_name = os.path.basename(im_pth)
            
        ## img/mask/cht_binary vars must be np.arrays
        if isinstance(ig, torch.Tensor):
            img_np = ig.cpu().numpy().squeeze() ## squeeze so no (1,1024,1024)
        elif isinstance(ig, np.ndarray):
            img_np = ig.squeeze()
        else:
            raise TypeError("image type is {type(ig)} not np.ndarray or .Tensor")   
        
        if mk is not None:
            if isinstance(mk, torch.Tensor):
                mask_np = mk.cpu().numpy().squeeze()
            elif isinstance(mk, np.ndarray):
                mask_np = mk.squeeze()
            else:
                raise TypeError("mask_np type is {type(mk)} not np.ndarray or .Tensor")   
                  ## since cropping -- need to relabel the crops
            if not np.issubdtype(mask_np.dtype, np.integer):
                mask_np = mask_np.astype(np.int32)
            mask_np, _, _ = relabel_sequential(mask_np)

        if cht_bin is not None:
            if isinstance(cht_bin, torch.Tensor):
                cht_binary_np = cht_bin.cpu().numpy().squeeze()
            elif isinstance(cht_bin, np.ndarray):
                cht_binary_np = cht_bin
            else:
                raise TypeError("cht binary type is {type(cht_bin)} not np.ndarray or .Tensor")   
            cht_binary_np = cht_binary_np.squeeze()
            if cht_binary_np.ndim == 3:
                if cht_binary_np.shape[0] == 1:      # (1,H,W)
                    cht_binary_np = cht_binary_np[0]
                elif cht_binary_np.shape[-1] == 1:   # (H,W,1)
                    cht_binary_np = cht_binary_np[..., 0]
                else:
                    raise ValueError(f"Expected single-channel mask, got shape {cht_binary_np.shape}")
            if cht_binary_np.ndim != 2:
                raise ValueError(f"Expected 2D mask after squeezing, got shape {cht_binary_np.shape}")
            if np.issubdtype(cht_binary_np.dtype, np.floating):
                cht_binary_np = np.rint(cht_binary_np).astype(np.int32, copy=False)
            
            cht_binary_np = (cht_binary_np > 0).astype(np.uint8)
        else:
            cht_binary_np = None

        if isinstance(ypd, torch.Tensor):
            y_probs = check_sigmoid(ypd)
            y_probs = y_probs.detach().cpu().numpy()  ## cleaning up y_pred to be binary label
            y_probs = y_probs.squeeze()
        elif isinstance(ypd, np.ndarray):
            y_probs = ypd.squeeze()
        else:
            raise TypeError("y_probs map type is {type(ypd)} not np.ndarray or .Tensor")   
        
        if save_prob_maps:
            probs_path = str(Path(im_pth).with_suffix("")) + "_probs.npy"
            np.save(probs_path, y_probs)
            assert os.path.exists(probs_path), f"probs_path {probs_path} did not save"

        if cht_bin is not None and y_probs.shape != cht_binary_np.shape:
            raise ValueError(f"predicted labels {y_probs.shape} and CHT masks {cht_binary_np.shape} must be same shape")
        
        if is_instance_labeled(y_probs):
            inst_seg = y_probs
            if cht_bin is not None:
                if isinstance(cht_binary_np, np.ndarray):
                  inst_seg[cht_binary_np == 0] = 0
                  
            if mk is None:
                print(f"min: {np.min(inst_seg)} max: {np.max(inst_seg)}")

                all_max_feret_diams = []
                all_min_ax_lens = []
                for i in regionprops(inst_seg):
                    all_max_feret_diams.append(i.feret_diameter_max) 
                    all_min_ax_lens.append(i.minor_axis_length) ## approx lower minimum
                sd_max_feret = stdev(all_max_feret_diams) if len(all_max_feret_diams) > 1 else None
                sd_min_ax_len = stdev(all_min_ax_lens) if len(all_min_ax_lens) > 1 else None
                avg_max_feret = sum(all_max_feret_diams) / len(all_max_feret_diams) if len(all_max_feret_diams) > 0 else None
                avg_min_ax_len = sum(all_min_ax_lens) / len(all_min_ax_lens) if len(all_min_ax_lens) > 0 else None
                cell_count = len(np.unique(inst_seg)) - 1 
                cell_max = np.max(inst_seg)
                metric_dict = {
                  "file": img_name,
                  "method": "connected_comp_fps",
                  "cellprob_threshold": float("nan"),
                  "cell_count": cell_count,
                  "sd_max_feret": sd_max_feret,
                  "sd_min_ax_len": sd_min_ax_len,
                  "avg_max_feret": avg_max_feret,
                  "avg_min_ax_len": avg_min_ax_len,
                }
                all_metrics.append(metric_dict)
            else:    
                for thresh in thresholds:
                    ap, tp, fp, fn = map(float, average_precision(mask_np, inst_seg, threshold=thresh))
                    metric_dict = {
                        "file": img_name,
                        "threshold": thresh,
                        "cellprob_threshold": float("nan"),
                        "epoch": epoch,
                        "inst_seg_type": "NA",
                        "train_test": train_test,
                        "ap": ap,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn
                        }
                    all_metrics.append(metric_dict)
            metrics_df = pd.DataFrame(all_metrics) ## df with all results per batch 
        else:  
            ## make sure only predicted cells are in cht  
            for cell_prob in cellprob_thresholds:
                cc_label_mask, watershed_mask, fps_mask = segment_cells_watershed_from_probs_rel(
                                                          img_np=img_np,
                                                          y_probs=y_probs,
                                                          cell_prob=cell_prob, ##iterate thru
                                                          cht_binary_np=cht_binary_np,
                                                          med_cell_area=med_cell_area,
                                                          ninety_five_perc_area=ninety_five_perc_area
                                                          )

                if mk is None:
                    fps_cellseg = regionprops(fps_mask)
                    
                    all_max_feret_diams = []
                    all_min_ax_lens = []
                    for f in fps_cellseg:
                        all_max_feret_diams.append(f.feret_diameter_max) 
                        all_min_ax_lens.append(f.minor_axis_length) ## approx lower minimum
                    sd_max_feret = stdev(all_max_feret_diams) if len(all_max_feret_diams) > 1 else None
                    sd_min_ax_len = stdev(all_min_ax_lens) if len(all_min_ax_lens) > 1 else None
                    avg_max_feret = sum(all_max_feret_diams) / len(all_max_feret_diams) if len(all_max_feret_diams) > 0 else None
                    avg_min_ax_len = sum(all_min_ax_lens) / len(all_min_ax_lens) if len(all_min_ax_lens) > 0 else None
                    cell_count = len(np.unique(fps_mask)) - 1 
                    cell_max = np.max(fps_mask)
                    metric_dict = {
                      "file": img_name,
                      "method": "connected_comp_fps",
                      "cellprob_threshold": cell_prob,
                      "cell_count": cell_count,
                      "sd_max_feret": sd_max_feret,
                      "sd_min_ax_len": sd_min_ax_len,
                      "avg_max_feret": avg_max_feret,
                      "avg_min_ax_len": avg_min_ax_len,
                    }
                    all_metrics.append(metric_dict)
      
                else:    
                    inst_masks =  {
                    "connected_comp": cc_label_mask,
                    "watershed_min_4": watershed_mask,
                    "fps": fps_mask,
                    }
                    
                    for name, array in inst_masks.items(): 
                        for thresh in thresholds:
                            ap, tp, fp, fn = map(float, average_precision(mask_np, array, threshold=thresh))
                            all_metrics.append({
                                "file": img_name,
                                "threshold": float(thresh),
                                "cellprob_threshold": float(cell_prob),
                                "epoch": int(epoch),
                                "inst_seg_type": name,
                                "train_test": train_test,
                                "ap": ap,
                                "tp": tp,
                                "fp": fp,
                                "fn": fn,                            
                                })

        if save_fps_dir is not None:
            splatter_img = randomized_label_map(inst_seg if is_instance_labeled(y_probs) else fps_mask)  # PIL
        
            base_img = Image.open(im_pth)
            if base_img.mode != "RGB":
                base_img = base_img.convert("RGB")
            if splatter_img.mode != "RGB":
                splatter_img = splatter_img.convert("RGB")
        
            base = os.path.splitext(os.path.basename(im_pth))[0]
            save_path = os.path.join(save_fps_dir, f"{base}_cellseg.png")
        
            w = max(base_img.width, splatter_img.width)
            h = base_img.height + splatter_img.height
        
            canvas = Image.new("RGB", (w, h), (0, 0, 0))
            canvas.paste(base_img, (0, 0))
            canvas.paste(splatter_img, (0, base_img.height))
            canvas.save(save_path)
        
            canvas.close()
            base_img.close()
            splatter_img.close()
                
    metrics_df = pd.DataFrame(all_metrics) ## df with all results per batch 
    return metrics_df, med_cell_area, ninety_five_perc_area
