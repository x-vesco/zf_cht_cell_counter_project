import os
import numpy as np

total_pos = 0
total_neg = 0
chem_screen_dir = "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root"
listofiles = os.listdir(chem_screen_dir)

for f in listofiles:
  if f.endswith("_seg.npy"):
      mask = np.load(os.path.join(chem_screen_dir, f), allow_pickle = True)
      mask = mask.item()
      mask = mask["masks"]
      pos_cells = np.sum(mask > 0)
      neg_cells = np.sum(mask == 0)
      total_pos += pos_cells
      total_neg += neg_cells

print(total_neg / total_pos)
