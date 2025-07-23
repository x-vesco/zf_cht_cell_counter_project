import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.measure import label, regionprops
import numpy as np
from scipy.spatial.distance import cdist
import math
from skimage.segmentation import relabel_sequential

# Load the seg mask
np_seg = np.load("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/stitched_10x_cht_rot_crop/runx_mcherry_inX_mtd_72hpf_06242024_red_03_seg.npy", allow_pickle = True)

np_seg_binary = (np_seg > 0).astype(int)

## baseline connected components 
cc_label = label(np_seg_binary)
props_cc = regionprops(cc_label)


def euclidean_dist(point, centroids):
    dist = np.sqrt(np.sum((point - centroids) ** 2, axis=1))
    return dist

g = []
np_seg_label = label(np_seg)
np_seg_props = regionprops(np_seg_label)
for n in np_seg_props:
    g.append(n.area)
mean_size = np.median(g)
ninety_fix_perc = np.percentile(g, 95)

def fps_split(region, mean_cell_size, full_mask, start_index = 1, niter = 20):
    best_mask = None
    best_score = np.inf
    n_pos_cell = max(1, math.floor(region.area / mean_size))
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

hist = []  
start_index = 1    
after_fps_cc = np.ones(np_seg_binary.shape, dtype = int) * 0 ## to store the final relabelled mask
for p in props_cc:
  if p.area > ninety_fix_perc and p.area > (2*mean_size):
    start_index, n_pos_cell = fps_split(region = p, 
                            full_mask = after_fps_cc, 
                            mean_cell_size = mean_size, 
                            start_index = start_index, 
                            niter = 100)
  else:
        for pt in p.coords: ## just relabelling to create unique labels
            after_fps_cc[pt[0], pt[1]] = start_index
        start_index += 1
    
      
