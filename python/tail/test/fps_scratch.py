import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.measure import label, regionprops
import numpy as np
from scipy.spatial.distance import cdist
import math
from skimage.segmentation import relabel_sequential
from skimage.feature import peak_local_max

g = []
np_seg_label = label(np_seg)
np_seg_props = regionprops(np_seg_label)
for n in np_seg_props:
    g.append(n.area)
mean_size = np.median(g)
ninety_fix_perc = np.percentile(g, 95)


def euclidean_dist(point, centroids):
    dist = np.sqrt(np.sum((point - centroids) ** 2, axis=1))
    return dist


def fps_split(region, mean_cell_area, full_mask, start_index = 1, niter = 20):
    '''
    args:
    region: from regionprops -- should be one cell label w/ uniq integer
    mean_cell_area:  for training: mean cell size of batch from ground truth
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
    n_pos_cell = max(1, math.floor(region.area / mean_cell_area))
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
            print(best_mask)
    ## relabelling based on start_index
    for i, pt in enumerate(coords):
        full_mask[pt[0], pt[1]] = best_mask[i] + start_index
    ## need idx for next cells         
    return start_index + n_pos_cell, n_pos_cell 

def fps_whole_one_img(wshd_mask, 
                      mean_cell_area, 
                      ninety_five_perc_area,
                      niter = 20):
    '''
    args:
    wshd_mask: watershed mask from compute_instance
    mean_cell_area (flt):  for training: mean cell size of batch from ground truth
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
      if p.area > ninety_five_perc_area and p.area > (2*mean_cell_area):
        start_index, n_pos_cell = fps_split(region = p, 
                                full_mask = after_fps_mask, 
                                mean_cell_area = mean_cell_area, 
                                start_index = start_index, 
                                niter = niter)
      else:
            for pt in p.coords: ## just relabelling to create unique labels
                after_fps_mask[pt[0], pt[1]] = start_index
            start_index += 1
    return(after_fps_mask)         

# Load the seg mask
np_seg = np.load("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/stitched_10x_cht_rot_crop/runx_mcherry_inX_mtd_72hpf_06242024_red_04_seg.npy", allow_pickle = True)

after_fps  = fps_whole_one_img(np_seg,
                      mean_cell_area = mean_size,
                      ninety_five_perc_area = ninety_fix_perc,
                      niter = 20)

        
## from chat-gpt --- need to learn on own
def randomized_label_map(label_image, seed=42):
    unique_labels = np.unique(label_image)
    rng = np.random.default_rng(seed)

    # Exclude 0 from shuffling
    labels_to_shuffle = unique_labels[unique_labels != 0]
    shuffled_indices = rng.permutation(len(labels_to_shuffle)) + 1  # avoid 0

    # Create mapping, keep 0 as 0
    label_remap = {0: 0}
    label_remap.update({orig: shuffled for orig, shuffled in zip(labels_to_shuffle, shuffled_indices)})

    # Apply mapping
    remapped = np.vectorize(label_remap.get)(label_image)

    return remapped


remapped = randomized_label_map(after_fps)

plt.imshow(remapped, cmap = "nipy_spectral")
plt.axis("off")
plt.show()

### FINDING TRAINING TO PLUG IN FOR TESTUNET 
cell_areas = []
peak_counts = []
train_dir = "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/wgt_stch_hspcs_patch_split/train"
train_files = os.listdir(train_dir)
for file in train_files:
    if file.endswith("_seg.npy"):
        mask = np.load(os.path.join(train_dir, file), allow_pickle = True)
        img = Image.open(os.path.join(train_dir, file.replace("_seg.npy", ".png"))).convert('L')
        img_np = np.array(img)
        np_seg_props = regionprops(mask)
        for n in np_seg_props:
            cell_areas.append(n.area)
            ## bounding box 
            minr, minc, maxr, maxc = n.bbox
            img_local = img_np[minr:maxr, minc:maxc]
            mask = np.zeros_like(img_local, dtype=bool)
            coords_shift = n.coords - np.array([minr, minc])
            mask[tuple(coords_shift.T)] = True
            peaks = peak_local_max(
                img_local,
                labels=mask.astype(np.uint8),
            )
            peak_count = peaks.shape[0]
            peak_counts.append(peak_count)

med_cell_area = np.median(cell_areas)
std_area = np.std(cell_areas)
two_sd_area = np.mean(cell_areas) + 2 * std_area
ninety_five_perc_area = np.percentile(cell_areas, 95)

