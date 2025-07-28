import copy
import os
import random
import shutil
from math import atan2, cos, sin, pi, log, sqrt, floor
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
from numpy import linalg as LA
from torch import optim, nn
from torch.utils.data import DataLoader, random_split
from torch.utils.data.dataset import Dataset
from torchvision import transforms
from datetime import datetime
import pandas as pd
from statistics import stdev

## realated to instance segmentation 
from scipy import ndimage as ndi
from skimage.segmentation import watershed, relabel_sequential
from skimage.feature import peak_local_max
from scipy.ndimage import find_objects, center_of_mass, mean, distance_transform_edt, label
from skimage.measure import regionprops, label
from skimage.morphology import remove_small_objects, dilation, footprint_rectangle
from cellpose import io, metrics, dynamics
from scipy.spatial.distance import cdist

def compute_pos_weight(dir, 
                      mask_type = "hspc", 
                      mask_suffix = "_seg.npy", 
                      squareroot = True):
    '''
    Computes the positive weight for a given directory -- allows for appropiate
    penalty for false negatives
    
    args:
      directory (where all training images/masks are)
      mask_type (str): hspc or tail -- semantic segmenation ROI
      sqrt (take square-root of pos_weight) False = neg/(pos*2)
    '''
    # calculating average weight for class imbalence
    if not os.path.exists(dir):
      dir = os.path.expanduser(dir)

    all_weights = []
    dir_terms = os.listdir(dir)
    threshold = 124 
    for filename in dir_terms:
      if filename.endswith(mask_suffix):
          mask_path = os.path.join(dir, filename)
          cht_region_path = mask_path.replace("_seg.npy", "_mask.png") # needed for hspc
          if mask_type == "tail":
              mask = Image.open(mask_path).convert("L")
              mask_array = np.array(mask)
              mask_np_binary = (mask_array > threshold).astype(np.uint8)
              pos_pixels = np.count_nonzero(mask_np_binary)
              neg_pixels = (np.size(mask_np_binary))-pos_pixels
          elif mask_type == "hspc" and os.path.exists(cht_region_path):
              cht = Image.open(cht_region_path).convert("L")
              cht_array = np.array(cht)
              cht_np_binary = (cht_array > 0).astype(np.uint8)
              hspc_np = np.load(mask_path, allow_pickle=True)
              if isinstance(hspc_np, np.ndarray) and hspc_np.dtype == object and hspc_np.size == 1:
                  hspc_np = hspc_np.item()
              if isinstance(hspc_np, dict):
                  hspc_np = hspc_np["masks"]
              hspc_np_binary = (hspc_np > 0).astype(int)
              pos_pixels = np.count_nonzero(hspc_np_binary)
              neg_pixels = np.count_nonzero(cht_np_binary)-pos_pixels
          elif mask_type == "hspc" and not os.path.exists(cht_region_path):
              hspc_np = np.load(mask_path, allow_pickle=True)
              if isinstance(hspc_np, np.ndarray) and hspc_np.dtype == object and hspc_np.size == 1:
                  hspc_np = hspc_np.item()
              if isinstance(hspc_np, dict):
                  hspc_np = hspc_np["masks"]
              hspc_np_binary = (hspc_np > 0).astype(int)
              pos_pixels = np.count_nonzero(hspc_np_binary)
              neg_pixels = (np.size(hspc_np_binary))-pos_pixels
          else:
              raise ValueError('mask_type: {mask_type} must be either "tail" or "hspc"')
          if pos_pixels == 0:
              print(f"Warning: no positive pixels in {filename}")
          else:    
              all_weights.append(neg_pixels/(pos_pixels*2))
          
    if all_weights:
        if squareroot:
            chosen_weight = sqrt(sum(all_weights) / len(all_weights))
            print(f"The weight of the is Sqrt(Neg/(Pos*2)) or {chosen_weight}")
        if not squareroot:
            chosen_weight = sum(all_weights) / len(all_weights)
            print(f"The weight of the is Neg/(Pos*2) or {chosen_weight}")
    else:
        print("No valid masks found — using pos_weight = 1")
        chosen_weight = float(1)
        
    return(chosen_weight)    

def calc_average_cell_diameter(dir, cell_ext = "_seg.npy"):
    '''
    Computes the average diameter of cell for given directory
    
    args:
      directory (where all training images/masks are)
      mask_type (str): hspc or tail -- semantic segmenation ROI
      sqrt (take square-root of pos_weight) False = neg/(pos*2)
    '''
    # calculating average weight for class imbalence
    if not os.path.exists(dir):
        dir = os.path.expanduser(dir)
    
    all_max_feret_diams = []
    all_min_ax_lens = []
    max_feret_min_ax_ratio = []
    dir_terms = os.listdir(dir)
    threshold = 124 
    for filename in dir_terms:
      if filename.endswith(cell_ext):
          seg_npy_path = os.path.join(dir, filename)
          cell_seg = np.load(seg_npy_path, allow_pickle=True)
          if isinstance(cell_seg, np.ndarray) and cell_seg.dtype == object and cell_seg.size == 1:
              cell_seg = cell_seg.item()
          if isinstance(cell_seg, dict):
              cell_seg = cell_seg["masks"]
          rp_cellseg = regionprops(cell_seg)
          for r in rp_cellseg:
              all_max_feret_diams.append(r.feret_diameter_max) 
              all_min_ax_lens.append(r.minor_axis_length) ## approx lower minimum
              if r.minor_axis_length > 0:
                  max_feret_min_ax_ratio.append(float(r.feret_diameter_max / r.minor_axis_length))
    sd_max_feret = stdev(all_max_feret_diams)
    sd_min_ax_len = stdev(all_min_ax_lens)
    avg_max_feret = sum(all_max_feret_diams) / len(all_max_feret_diams)
    avg_min_ax_len = sum(all_min_ax_lens) / len(all_min_ax_lens)
    print(f"Average cell MAX feret diameter: {avg_max_feret} sd: {sd_max_feret}")
    print(f"Average cell MIN axis length: {avg_min_ax_len} sd: {sd_min_ax_len}")
    
    return float(avg_max_feret), max_feret_min_ax_ratio
    

  
### adapted from  https://github.com/robomorelli/cell_counting_yellow/blob/master/utils.py
def make_and_save_weights(dir,  
                          sigma=4.1, 
                          maximum=7, 
                          print_img=False, 
                          cell_ext = "_seg.npy", 
                          new_ext = "_weight.npy"):
    if not os.path.exists(dir):
      dir = os.path.expanduser(dir)

    all_weights = []
    dir_terms = os.listdir(dir)

    for filename in dir_terms:
          seg_npy_path = os.path.join(dir, filename)
          weight_npy_path = seg_npy_path.replace(cell_ext, new_ext)
          if filename.endswith(cell_ext) and not os.path.exists(weight_npy_path):
              cell_seg = np.load(seg_npy_path, allow_pickle=True)
              if isinstance(cell_seg, np.ndarray) and cell_seg.dtype == object and cell_seg.size == 1:
                  cell_seg = cell_seg.item()
              if isinstance(cell_seg, dict):
                  cell_seg = cell_seg["masks"]           
              ## start of "math" for creating these weight maps 
              if np.max(cell_seg) < 1:
                  rescale_mask = np.ones((cell_seg.shape[0], cell_seg.shape[1]), dtype = np.float32)
              else:
                  hspcs_binary = (cell_seg > 0).astype(int)
                  hspcs_mask, _, _ = relabel_sequential(cell_seg) ## b/c crops may not be sequential
                  hspcs_objs = find_objects(hspcs_mask)
                  
                  ## creating areas where appropiate to have weights greater than 1 
                  hspcs_inv = cv2.bitwise_not(hspcs_binary)
                  hspcs_surround = dilation(hspcs_binary, footprint_rectangle((20, 20)))
                  hspcs_ring = cv2.bitwise_and(hspcs_inv, hspcs_surround)
                  hspcs_ring = hspcs_ring.astype(np.uint8)
                
                  ## storage for weights 
                  weighted_mask = np.zeros((hspcs_mask.shape[0], hspcs_mask.shape[1]), dtype = np.float32)
                
                  for idx,obj in enumerate(hspcs_objs):
                      if obj is None:
                          continue
                        
                      new_image = np.zeros_like(hspcs_mask)
                      new_image[obj[0].start:obj[0].stop,obj[1].start:obj[1].stop] = hspcs_binary[obj]
                
                      inverted = np.where(new_image == 0, 1, 0).astype(np.uint8)
                
                      distance = distance_transform_edt(inverted)
                      w = np.zeros((distance.shape[0],distance.shape[1]), dtype=np.float32)
                      w1 = np.zeros((distance.shape[0],distance.shape[1]), dtype=np.float32)
                
                      for i in range(distance.shape[0]):
                
                          for j in range(distance.shape[1]):
                
                              if distance[i, j] != 0:
                                  print(f"distance[{i},{j}] = {distance[i,j]}, type = {type(distance[i,j])}")
                                  print(f"sigma = {sigma}, type = {type(sigma)}")

                                  w[i, j] = 1.*np.exp((-1 * (distance[i,j]) ** 2) / (2 * (sigma ** 2)))
                
                              else:
                
                                  w[i, j] = 1
                
                          ## only weights in areas close to cells -- but not in ROIs
                          weighted_mask = cv2.add(weighted_mask, w, mask = hspcs_ring)
                
                  # range is 1-max 
                  full_weight_mask = np.clip(weighted_mask, 1, weighted_mask.max())
                
                  norm_weight_mask = (full_weight_mask - full_weight_mask.min()) / (full_weight_mask.max() - full_weight_mask.min())
                  ## creating file mask where heighest value is heighest value of pos weight
                  rescale_mask = (norm_weight_mask)*(maximum - 1) + 1
                  rescale_mask[hspcs_binary == 1] = maximum
                  ## saving mask as 2d np(float32) array 
                  rescale_mask = rescale_mask.astype(np.float32)
                  np.save(weight_npy_path, rescale_mask)
      
                  if print_img:
                      plt.imshow(rescale_mask, cmap='plasma')
                      plt.show()


def match_cells_to_rois_hungarian(cell_seg, notperf_cell_indices, notperf_roi_pairs, min_pos_dis):
    from scipy.optimize import linear_sum_assignment
    from math import sqrt

    """
     one-to-one assignment between unmatched cells and ROI points using the hungrian cost-reduction algo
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


def compute_annot_agreement_hungarian(roi_dir, 
                            root_dir, 
                            simp_npy, 
                            name_of_annotator = "johndoe",
                            print_overlap_img = True, 
                            min_pos_dis = 3):
    '''
    arg:
    roi_dir (str): path to file directory with .roi for images of interest 
    root_dir (str): path to file directory with _seg.npy for images of interest
    name_of_annotator: name of whoever did .roi annotations -- Konur is our gt atm
    print_overlap_img (bol): print images that overlay masks according to agreement
    
    return:
    roi_dir/inter_human_agreement_results/NAME.csv -- csv with results
    IN FUTURE HAVE IT PRINT OFF IMAGES ------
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
  
    ## saving date of testing
    mdy = datetime.now().strftime("%m%d%Y")
    
    ## save path for summmary stats csv
    int_hum_dir = os.path.join(roi_dir, "inter_human_agreement_results")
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

            

    for file in roi_terms:
        file_path = os.path.join(roi_dir, file)
        alt_dir_path = os.path.join(root_dir, file)
        if file.endswith('.roi'):
            if re.match(r"\d{8}", file):
                seg_npy_path = find_alt_match(file, root_dir)
            else:    
                seg_npy_path = alt_dir_path.replace(".roi", "_seg.npy")
            if seg_npy_path is not None and os.path.exists(seg_npy_path):
                seg_npy_rootname = os.path.basename(seg_npy_path)
                seg_npy_base = seg_npy_rootname.replace("_seg.npy", "")
                cell_seg = np.load(seg_npy_path, allow_pickle=True)
                if not simp_npy:
                    cell_seg = cell_seg.item()
                    cell_seg = cell_seg["masks"]
                    
                ## loading in .roi to readable format    
                roi_loaded = read_roi_file(file_path)
                roi_basename = os.path.basename(file_path)
                root_name = roi_basename.replace(".roi","")
                roi_data = roi_loaded[root_name]
                roi_pairs_np = list(zip(roi_data['x'], roi_data['y']))
            
                ## find overlap
                np_roi_pairs = [(y, x) for x, y in zip(roi_data['x'], roi_data['y'])]
                seen_labels = set()
                matched_cell_indices = []
                notperf_cell_indices = []
                notperf_roi_pairs = []
                
                for y, x in np_roi_pairs:
                    label = cell_seg[y, x]
                    if label != 0 and label not in seen_labels:
                        matched_cell_indices.append(label)
                        seen_labels.add(label)
                    else:
                        notperf_roi_pairs.append((y, x))                
                ## find cells that do not have .roi points inside
                uniq = np.unique(cell_seg)
                if 0 in uniq:
                    uniq_cells = np.delete(uniq, np.where(uniq == 0))
                else:
                    uniq_cells = uniq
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
                count_second_annotator = len(roi_pairs_np)
                tp = len(matched_cell_indices) + len(used_cells)
                fp = len(nomatch_roi_pairs)
                fn = len(nomatch_cell_indices)  ## no such thing as tn
                precision = tp / (tp + fp) if (tp+fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = (2 * precision * recall) / (precision * recall) if (precision * recall) > 0 else 0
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
                if print_overlap_img and random.random() > 0.9:
                    from PIL import Image
                    from matplotlib.colors import ListedColormap
                    if os.path.exists(os.path.join(root_dir, seg_npy_base+'.tif')):
                        load_img = Image.open(os.path.join(root_dir, seg_npy_base+'.tif'))
                        np_img = np.array(load_img)
                    elif os.path.exists(os.path.join(root_dir, seg_npy_base+'.png')):
                        load_img = Image.open(os.path.join(root_dir, seg_npy_base+'.png'))
                        np_img = np.array(load_img)
                    else: ## will only show overlap if no image 
                        np_img = np.zeros_like(cell_seg)
                        
                    ## BOUNDING FROM CELLS
                    ys, xs = np.where(cell_seg > 0)
                    minr, maxr = ys.min(), ys.max()
                    minc, maxc = xs.min(), xs.max()
                    
                    if nomatch_roi_pairs:
                        nomatched_xy = [(x, y) for y, x in nomatch_roi_pairs]
                        x_u, y_u = zip(*nomatched_xy)
                        if minr and maxr and minc and maxr:
                            minr = min(minr, np.min(y_u))
                            minc = min(minc, np.min(x_u))
                            maxr = max(maxr, np.max(y_u))
                            maxc = max(maxc, np.max(x_u))
                            x_u = x_u - minc
                            y_u = y_u - minr

                    overlay = np.zeros_like(cell_seg)
                    
                    for i in matched_cell_indices:
                        overlay[cell_seg == i] = 1  
                    for j in nomatch_cell_indices:
                        overlay[cell_seg == j] = 2
                    
                    transparent_cmap = ListedColormap([
                        [0, 0, 0, 0], # transparent background 
                        [0.05769, 0.98076, 0.30769, 1.0], # neon green for matched cells
                        [0.0, 1.0, 1.0, 1.0], # cyan for unmatched cells
                    ])    

                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(10, 10))
                    if minr and maxr and minc and maxr:
                        ax.imshow(np_img[minr:maxr, minc:maxc])
                    else:
                        ax.imshow(np_img)
                    if minr and maxr and minc and maxr:
                        ax.imshow(overlay[minr:maxr, minc:maxc], cmap=transparent_cmap, alpha = 0.7)
                    else:
                        ax.imshow(overlay, cmap=transparent_cmap, alpha = 0.7)
                    if nomatch_roi_pairs:
                        ax.scatter(x_u, y_u, c='magenta', s=1)
                        
                    ax.legend()
                    ax.axis('off')
                    plt.tight_layout()
                    plt.show()
                    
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
    niter: number of iterations of fps to find most "even" split of region
                - needed because fps starts w/ random seed
    returns:
      full_mask but w/ relabelled area at region label
    '''
    best_mask = None
    best_score = np.inf
    n_pos_cell = max(1, floor(region.area / med_cell_area))
    hist = []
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
    niter: number of iterations of fps to find most "even" split of region
                - needed because fps starts w/ random seed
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
      if p.area > ninety_five_perc_area and p.area > (2*med_cell_area) and peak_count > 1:
        start_index, n_pos_cell = fps_split(region = p, 
                                            full_mask = after_fps_mask, 
                                            med_cell_area = med_cell_area, 
                                            start_index = start_index, 
                                            niter = niter)
      else:
            for pt in p.coords: ## just relabelling to create unique labels
                after_fps_mask[pt[0], pt[1]] = start_index
            start_index += 1
    return(after_fps_mask)        

    
  
# root_dir = ("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024")
# roi_dir = ("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/second_annot_images/AC_annotated_06172024")
# compute_annot_agreement_hungarian(roi_dir = roi_dir,
#                             root_dir = root_dir,
#                             simp_npy = False,
#                             name_of_annotator = "johndoe",
#                             print_overlap_img = True,
#                             min_pos_dis = 5)

# dir = ("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/wgt_stch_hspcs_patch")

# chosen_weight = compute_pos_weight(dir, mask_type = "hspc", mask_suffix = "_seg.npy", squareroot = True)
# cell_diam, ratio =  calc_average_cell_diameter(dir, cell_ext = "_seg.npy")
# 
# make_and_save_weights(dir,
#                       sigma=cell_diam,
#                       maximum=chosen_weight,
#                       print_img=False,
#                       cell_ext = "_seg.npy",
#                       new_ext = "_weight.npy")

