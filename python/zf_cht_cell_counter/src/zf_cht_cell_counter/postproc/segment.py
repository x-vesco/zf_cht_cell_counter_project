import math
from typing import Optional

import numpy as np

from scipy import ndimage as ndi

from skimage.measure import regionprops, label as sk_label
from skimage.feature import peak_local_max
from skimage.segmentation import watershed, relabel_sequential
from skimage.morphology import remove_small_objects
from skimage.filters import gaussian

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


def cc_watershed_cellwise(
    img_np: np.ndarray,
    yb: np.ndarray,
    *,
    min_distance: int,
    thr_relative: float = 0.1,
):
    cc = sk_label(yb, return_num=False)
    out = np.zeros_like(cc, dtype=np.int32)
    img_smooth = gaussian( # smooth once globally
        img_np.astype(np.float32, copy=False),
        sigma=1.0,
        preserve_range=True,
    )
    next_id = 1
    sub_to_cc = {}
    for lab in range(1, int(cc.max()) + 1):
        region = cc == lab
        if not np.any(region):
            continue
        roi_area = int(region.sum())
        roi_radius = np.sqrt(roi_area / np.pi)
        local_min_distance = max(
            int(min_distance),
            int(round(0.5 * roi_radius)),
        )
        coords = peak_local_max(
            image=img_smooth,
            labels=region.astype(np.int32),
            min_distance=local_min_distance,
            threshold_rel=thr_relative,
            exclude_border=False,
        )
        
        if coords.shape[0] <= 1:
            out[region] = next_id
            sub_to_cc[next_id] = lab
            next_id += 1
            continue
        local_max = np.zeros_like(region, dtype=bool)
        local_max[tuple(coords.T)] = True
        markers = ndi.label(local_max)[0]
        ws = watershed(
            -img_smooth,
            markers=markers,
            mask=region,
        )
        for k in range(1, int(ws.max()) + 1):
            out[ws == k] = next_id
            sub_to_cc[next_id] = lab
            next_id += 1

    return out, cc


def _as_grayscale_float(img_np: np.ndarray) -> np.ndarray:
    if img_np.ndim == 3 and img_np.shape[-1] == 3:  # HWC
        return (0.2989 * img_np[..., 0] + 0.5870 * img_np[..., 1] + 0.1140 * img_np[..., 2]).astype(np.float32, copy=False)
    if img_np.ndim == 3 and img_np.shape[0] == 3:  # CHW
        return (0.2989 * img_np[0] + 0.5870 * img_np[1] + 0.1140 * img_np[2]).astype(np.float32, copy=False)
    if img_np.ndim != 2:
        raise ValueError(f"img_np must be 2D (or RGB 3-channel), got shape {img_np.shape}")
    return img_np.astype(np.float32, copy=False)


def _semantic_mask_from_probs(
    *,
    y_probs: np.ndarray,
    cell_prob: float,
    cht_binary_np: Optional[np.ndarray],
    med_cell_area: float,
    minsize_frac_area: float,
) -> tuple[np.ndarray, int]:
    yb = y_probs >= float(cell_prob)
    if cht_binary_np is not None:
        if cht_binary_np.shape != yb.shape:
            raise ValueError("cht_binary_np must match probabilty shape")
        yb &= cht_binary_np > 0

    if med_cell_area is not None and math.isfinite(float(med_cell_area)):
        min_size_px = max(4, int(round(minsize_frac_area * float(med_cell_area))))
    else:
        min_size_px = 4
    return remove_small_objects(yb, min_size=min_size_px), min_size_px


def _sort_unique_peak_coords(coords: np.ndarray, img: np.ndarray) -> np.ndarray:
    if coords.size == 0:
        return coords.reshape(0, 2).astype(np.int64, copy=False)
    coords = np.unique(coords.astype(np.int64, copy=False), axis=0)
    order = np.lexsort((coords[:, 1], coords[:, 0], -img[coords[:, 0], coords[:, 1]]))
    return coords[order]


def _brightest_component_pixel(region: np.ndarray, img_smooth: np.ndarray) -> np.ndarray:
    coords = np.argwhere(region)
    vals = img_smooth[coords[:, 0], coords[:, 1]]
    max_val = vals.max()
    tied = coords[vals == max_val]
    order = np.lexsort((tied[:, 1], tied[:, 0]))
    return tied[order[:1]]


def _component_peaks(
    *,
    img_smooth: np.ndarray,
    region: np.ndarray,
    min_distance: int,
    thr_relative: float,
    background_percentile: float,
) -> np.ndarray:
    region_vals = img_smooth[region]
    background = float(np.percentile(region_vals, background_percentile))
    maximum = float(region_vals.max())
    threshold_abs = background + float(thr_relative) * (maximum - background)
    coords = peak_local_max(
        image=img_smooth,
        labels=region.astype(np.int32),
        min_distance=int(min_distance),
        threshold_abs=threshold_abs,
        threshold_rel=None,
        exclude_border=False,
    )
    coords = _sort_unique_peak_coords(coords, img_smooth)
    if coords.shape[0] == 0:
        coords = _brightest_component_pixel(region, img_smooth)
    return coords


def _deterministic_fps_seeds(region: np.ndarray, initial_seeds: np.ndarray, target_count: int) -> np.ndarray:
    coords = np.argwhere(region).astype(np.int64, copy=False)
    seeds = [tuple(map(int, xy)) for xy in initial_seeds]
    seen = set(seeds)
    while len(seeds) < int(target_count):
        seed_arr = np.asarray(seeds, dtype=np.int64)
        diff = coords[:, None, :] - seed_arr[None, :, :]
        min_sq = np.min(np.sum(diff * diff, axis=2), axis=1)
        order = np.lexsort((coords[:, 1], coords[:, 0], -min_sq))
        for idx in order:
            cand = tuple(map(int, coords[idx]))
            if cand not in seen:
                seeds.append(cand)
                seen.add(cand)
                break
        else:
            break
    return np.asarray(seeds, dtype=np.int64)


def _markers_from_coords(shape: tuple[int, int], coords: np.ndarray) -> np.ndarray:
    markers = np.zeros(shape, dtype=np.int32)
    for marker_id, (r, c) in enumerate(coords, start=1):
        markers[int(r), int(c)] = marker_id
    return markers


def segment_cells_watershed_from_probs_rel_peak_augmented(
    *,
    img_np: np.ndarray,
    y_probs: np.ndarray,
    cell_prob: float,
    med_cell_area: float,
    ninety_five_perc_area: float,
    cht_binary_np: Optional[np.ndarray] = None,
    thr_relative: float = 0.4,
    minsize_frac_area: float = 0.25,
    min_distance_frac_radius: float = 0.25,
    gaussian_sigma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic peak-augmented FPS pathway for A/B testing.

    Peaks are detected exactly once per original semantic connected component using
    a component-local absolute intensity threshold. Detected peaks are retained as
    watershed markers, then deterministic farthest-point sampling adds only the
    missing markers required by area-derived split gates.
    """
    background_percentile = 100 * thr_relative
    img_np = _as_grayscale_float(img_np)
    if y_probs.shape != img_np.shape:
        raise ValueError(f"y_probs shape {y_probs.shape} must match img_np {img_np.shape}")

    yb, _ = _semantic_mask_from_probs(
        y_probs=y_probs,
        cell_prob=cell_prob,
        cht_binary_np=cht_binary_np,
        med_cell_area=med_cell_area,
        minsize_frac_area=minsize_frac_area,
    )
    if not np.any(yb):
        empty = np.zeros_like(yb, dtype=np.int32)
        return empty, empty, empty

    cell_radius = float(np.sqrt(float(med_cell_area) / np.pi))
    base_min_distance = max(1, int(round(min_distance_frac_radius * cell_radius)))
    img_smooth = gaussian(img_np, sigma=gaussian_sigma, preserve_range=True)
    cc_label_mask = sk_label(yb, return_num=False).astype(np.int32, copy=False)
    peak_only_full = np.zeros_like(cc_label_mask, dtype=np.int32)
    augmented_full = np.zeros_like(cc_label_mask, dtype=np.int32)
    next_peak_id = 1
    next_aug_id = 1

    for prop in regionprops(cc_label_mask):
        minr, minc, maxr, maxc = prop.bbox
        region = cc_label_mask[minr:maxr, minc:maxc] == prop.label
        local_img = img_smooth[minr:maxr, minc:maxc]
        roi_area = int(prop.area)
        roi_radius = np.sqrt(roi_area / np.pi)
        local_min_distance = max(base_min_distance, int(round(0.5 * roi_radius)))
        local_peaks = _component_peaks(
            img_smooth=local_img,
            region=region,
            min_distance=local_min_distance,
            thr_relative=thr_relative,
            background_percentile=background_percentile,
        )
        peak_count = int(local_peaks.shape[0])
        area_count = max(1, int(math.floor(float(roi_area) / float(med_cell_area) + 0.5)))
        cond_mid = (2 * med_cell_area < roi_area < 50 * med_cell_area) and (peak_count > 1)
        cond_large = 2.5 * med_cell_area < roi_area < 50 * med_cell_area
        if roi_area > ninety_five_perc_area and (cond_mid or cond_large):
            target_count = max(peak_count, area_count)
        else:
            target_count = max(1, peak_count)
        augmented_seeds = _deterministic_fps_seeds(region, local_peaks, target_count)

        for dest, seeds, next_id in ((peak_only_full, local_peaks, next_peak_id), (augmented_full, augmented_seeds, next_aug_id)):
            markers = _markers_from_coords(region.shape, seeds)
            ws = watershed(-local_img, markers=markers, mask=region)
            for lab in range(1, int(ws.max()) + 1):
                rr, cc = np.nonzero(ws == lab)
                dest[rr + minr, cc + minc] = next_id
                next_id += 1
            if dest is peak_only_full:
                next_peak_id = next_id
            else:
                next_aug_id = next_id

    peak_only_full, _, _ = relabel_sequential(peak_only_full)
    augmented_full, _, _ = relabel_sequential(augmented_full)
    return cc_label_mask.astype(np.int32), peak_only_full.astype(np.int32), augmented_full.astype(np.int32)
  
def segment_cells_watershed_from_probs_rel(
    *,
    img_np: np.ndarray,
    y_probs: np.ndarray,
    cell_prob: float,
    med_cell_area: float,
    ninety_five_perc_area: float,
    cht_binary_np: Optional[np.ndarray] = None,
    thr_relative: float = 0.25, ## multiply number to max intensity
    minsize_frac_area: float = 0.4, ## minimal fraction of median area
    min_distance_frac_radius: float = 0.25, ## minimum frac of cell radius to count as diff points in watershed
    niter: int = 20,
    pathway: str = "peak_augmented_fps",
    gaussian_sigma: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    if pathway not in {"legacy", "peak_augmented_fps"}:
        raise ValueError("pathway must be 'legacy' or 'peak_augmented_fps'")
    if pathway == "peak_augmented_fps":
        return segment_cells_watershed_from_probs_rel_peak_augmented(
            img_np=img_np,
            y_probs=y_probs,
            cell_prob=cell_prob,
            med_cell_area=med_cell_area,
            ninety_five_perc_area=ninety_five_perc_area,
            cht_binary_np=cht_binary_np,
            thr_relative=thr_relative,
            minsize_frac_area=minsize_frac_area,
            min_distance_frac_radius=min_distance_frac_radius,
            gaussian_sigma=gaussian_sigma
            )
        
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
                                        thr_relative=thr_relative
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
