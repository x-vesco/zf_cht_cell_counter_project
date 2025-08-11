import os
import numpy as np
from statistics import stdev
from skimage.measure import regionprops


total_pos = 0
total_neg = 0
stch_dir = "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root"
stchoffiles = os.listdir(stch_dir)
heights = []
widths = []
cell_areas = []
for f in stchoffiles:
  if f.endswith("_seg.npy"):
      mask = np.load(os.path.join(stch_dir, f), allow_pickle = True)
      mask = mask.item()
      mask = mask["masks"]
      np_seg_props = regionprops(mask)
      for n in np_seg_props:
          cell_areas.append(n.area)
      med_cell_area = np.mean(cell_areas)
      std_cell_area = stdev(cell_areas)
      ninety_five_perc_area = np.percentile(cell_areas, 95)
      pos_cells = np.sum(mask > 0)
      neg_cells = np.sum(mask == 0)
      total_pos += pos_cells
      total_neg += neg_cells
      h, w = np.shape(mask)
      heights.append(h)
      widths.append(w)
print(total_neg / total_pos)
print("-------CHEM SCREEN IMAGES ONLY STATS BELOW-------")
print(f"Average height:{sum(heights) / len(heights)}")
print(f"Std height: {stdev(heights)}")
print(f"Average width:{sum(widths) / len(widths)}")
print(f"Std width: {stdev(widths)}")
print(f"CELL size mean: {med_cell_area} 95th perecentile: {ninety_five_perc_area} stdev {std_cell_area}")

import matplotlib.pyplot as plt

# Scatter plot of image dimensions
plt.figure(figsize=(8, 6))
plt.scatter(widths, heights, alpha=0.7, edgecolors='k')
plt.xlabel("Width (pixels)")
plt.ylabel("Height (pixels)")
plt.title("Scatter Plot of Image Widths vs Heights")

plt.axvline(x=2048, color='red', linestyle='--', label='Max Width = 2048')
plt.axhline(y=2048, color='blue', linestyle='--', label='Max Height = 2048')

plt.grid(True)
plt.tight_layout()
plt.show()


total_pos = 0
total_neg = 0
stch_dir = "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations"
stchoffiles = os.listdir(stch_dir)
heights = []
widths = []
cell_areas = []
for f in stchoffiles:
  if f.endswith("_seg.npy"):
      mask = np.load(os.path.join(stch_dir, f), allow_pickle = True)
      mask = mask.item()
      mask = mask["masks"]
      np_seg_props = regionprops(mask)
      for n in np_seg_props:
          cell_areas.append(n.area)
      med_cell_area = np.mean(cell_areas)
      std_cell_area = stdev(cell_areas)
      ninety_five_perc_area = np.percentile(cell_areas, 95)

      pos_cells = np.sum(mask > 0)
      neg_cells = np.sum(mask == 0)
      total_pos += pos_cells
      total_neg += neg_cells
      h, w = np.shape(mask)
      heights.append(h)
      widths.append(w)
print(total_neg / total_pos)
print("-------STITCH KEYCHANCE IMAGES ONLY STATS BELOW-------")
print(f"Average height:{sum(heights) / len(heights)}")
print(f"Std height: {stdev(heights)}")
print(f"Average width:{sum(widths) / len(widths)}")
print(f"Std width: {stdev(widths)}")
print(f"CELL size mean: {med_cell_area} 95th perecentile: {ninety_five_perc_area} stdev {std_cell_area}")

