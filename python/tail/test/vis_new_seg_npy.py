import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Load the seg mask
img = np.load("/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/cht_images_rotated_padded_by_predictions/B6_3.333333uM_ibrutinib_20x_10122024_red_seg.npy")

# get  labels
labels = np.unique(img)
n = len(labels)

# Get a colormap with at least n_labels colors
cmap = plt.get_cmap('tab20', n)

# Create RGB image
colored_img = np.zeros((*img.shape, 3), dtype=np.uint8)
for i, label in enumerate(labels):
    if label == 0:
        continue  # skip background
    colored_img[img == label] = (np.array(cmap(i)[:3]) * 255).astype(np.uint8)

# Show image
plt.imshow(colored_img)
plt.axis("off")
plt.show()
