import numpy as np
from cellpose import plot, utils, io
import matplotlib.pyplot as plt


tail_mask_path = os.path.expanduser('/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations/runx_mcherry_inX_mtd_72hpf_06242024_red_02_mask.png')
tail_cell_path = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx1_mCherry/06172024_annotated_images_masks/runx_mcherry_inX_mtd_72hpf_06242024_red_02_seg.npy")


# load tail mask
tail_mask = io.imread(tail_mask_path)

# load cell segmentation mask
seg_mask = np.load(tail_cell_path, allow_pickle=True).item()  # (480,640)

# plot image with masks overlaid
mask_RGB = plot.mask_overlay(tail_mask, seg_mask['masks'],
                        colors=np.array(seg_mask['colors']))



# plot image with outlines overlaid in red
outlines = utils.outlines_list(seg_mask['masks'])

plt.imshow(mask_RGB)
plt.axis('off')
for o in outlines:
    plt.plot(o[:,0], o[:,1], color='r')


