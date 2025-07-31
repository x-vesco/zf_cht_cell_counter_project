import os
import numpy as np

total_pos = 0
total_neg = 0
for f in listofiles:
  if f.endswith("_seg.npy"):
      mask = np.load(f, allow_pickle = True)
      mask = mask.item()
      mask = mask["masks"]
      pos_cells = np.sum(mask > 0)
      neg_cells = np.sum(mask == 0)
      total_pos += pos_cells      
      total_neg += neg_cells
