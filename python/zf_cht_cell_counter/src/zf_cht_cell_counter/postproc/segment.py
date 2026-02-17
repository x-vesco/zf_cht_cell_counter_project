import math
from typing import Optional

import numpy as np

from scipy import ndimage as ndi

from skimage.measure import regionprops, label as sk_label
from skimage.feature import peak_local_max
from skimage.segmentation import watershed, relabel_sequential
from skimage.morphology import remove_small_objects

from scipy.spatial.distance import cdist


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
  
def cc_watershed_cellwise(
    img_np: np.ndarray,
    yb: np.ndarray,
    *,
    min_distance: int,
    thr_rel: float = 0.0,
):
    cc = sk_label(yb, return_num=False) ##  connected components
    out = np.zeros_like(cc, dtype=np.int32) ## output 

    next_id = 1 ## counter for ID
    sub_to_cc = {}  # optional: map new_id -> original cc label

    for lab in range(1, int(cc.max()) + 1):
        region = (cc == lab) ## only where at index
        if not np.any(region): ## skip if no pixels
            continue

        # only peaks inside this CC
        coords = peak_local_max(
            image=img_np,
            labels=region.astype(np.int32),
            min_distance=min_distance,
            threshold_rel=thr_rel,
            exclude_border=False,
        )

        # if 0 or 1 peak, keep as CC label
        if coords.shape[0] <= 1:
            out[region] = next_id
            sub_to_cc[next_id] = lab
            next_id += 1
            continue

        # many peaks -> watershed split INSIDE THIS CC ONLY
        local_max = np.zeros_like(region, dtype=bool)
        local_max[tuple(coords.T)] = True
        markers = ndi.label(local_max)[0]
        ws = watershed(-img_np, markers=markers, mask=region)
        
        # ws pieces written into new np out w/ new labels
        for k in range(1, int(ws.max()) + 1):
            out[ws == k] = next_id
            sub_to_cc[next_id] = lab
            next_id += 1

    return out, cc

def segment_cells_watershed_from_probs_rel(
    *,
    img_np: np.ndarray,
    y_probs: np.ndarray,
    cell_prob: float,
    med_cell_area: float,
    ninety_five_perc_area: float,
    cht_binary_np: Optional[np.ndarray] = None,
    thr_percentile: float = 75, ## percentile to 750th 
    minsize_frac_area: float = 0.05, ## minimal fraction area
    min_distance_frac_radius: float = 0.25, ## minimum frac of cell radius to count as diff points in watershed
    niter: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    if img_np.ndim == 3 and img_np.shape[-1] == 3:  # HWC 
        img_np = (0.2989 * img_np[..., 0] + 0.5870 * img_np[..., 1] + 0.1140 * img_np[..., 2]).astype(np.float32, copy=False)
    elif img_np.ndim == 3 and img_np.shape[0] == 3:  # CHW 
        img_np = (0.2989 * img_np[0] + 0.5870 * img_np[1] + 0.1140 * img_np[2]).astype(np.float32, copy=False)
    elif img_np.ndim != 2:
        raise ValueError(f"img_np must be 2D (or RGB 3-channel), got shape {img_np.shape}")
      
    if y_probs.shape != img_np.shape:
        raise ValueError(f"y_probs shape {y_probs.shape} must match img_np {img_np.shape}")

    ## binary mask from probs -- restrict to CHT, if possible
    yb = (y_probs >= float(cell_prob))
    if cht_binary_np is not None:
        if cht_binary_np.shape != yb.shape:
            raise ValueError("cht_binary_np must match probabilty shape")
        yb &= (cht_binary_np > 0)
        
    if med_cell_area is not None and math.isfinite(float(med_cell_area)):
        # remove small objects -- 4 is just  small for any cell to be confident
        min_size_px = max(4, int(round(minsize_frac_area * float(med_cell_area))))
    else:
        min_size_px = 4 

    yb = remove_small_objects(yb, min_size=min_size_px)

    if not np.any(yb):
        empty = np.zeros_like(yb, dtype=np.int32)

        return empty, empty, empty

    ## min_distance from fraction of cell radius
    cell_radius = float(np.sqrt(float(med_cell_area) / np.pi))
    min_distance = max(1, int(round(min_distance_frac_radius * cell_radius)))

    watershed_mask, cc_label_mask = cc_watershed_cellwise(
                                        img_np=img_np,
                                        yb=yb,
                                        min_distance=min_distance,
                                        thr_rel=thr_percentile,
    )
    fps_mask = fps_whole_one_img(
        wshd_mask=watershed_mask,
        img_np=img_np,
        med_cell_area=med_cell_area,
        ninety_five_perc_area=ninety_five_perc_area,
        niter=niter,
    )
    
    if cht_binary_np is not None:
        if cht_binary_np.shape != fps_mask.shape:
            raise ValueError("cht_binary_np must match fps_mask shape")
        fps_mask[cht_binary_np == 0] = 0

    return cc_label_mask, watershed_mask.astype(np.int32), fps_mask
