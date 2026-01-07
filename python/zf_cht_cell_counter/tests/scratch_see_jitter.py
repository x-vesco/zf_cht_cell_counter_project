import torch
import os
import torchvision.transforms.functional as TF
import torchvision.transforms as T
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import random
from pathlib import Path

# IMG_PATH = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images/runx_mcherry_inX_mtd_72hpf_06242024_red_10.tif")
# 
# img = Image.open(IMG_PATH)
# img_t = TF.to_tensor(img)
# for i in range(1, 11): 
#     g = False
#     if random.random() < 0.75:
#         image_patch = TF.adjust_brightness(img_t, random.uniform(0.8, 1.2))
#     if random.random() < 0.75:
#         image_patch = TF.adjust_contrast(img_t, random.uniform(0.8, 1.2))
#     if image_patch.shape[0] == 3 and random.random() < 0.3:
#         image_patch = TF.adjust_saturation(img_t, random.uniform(0.95, 1.05))
#         
#     if isinstance(image_patch, torch.Tensor):
#         img_arr = image_patch.detach().cpu().permute(1, 2, 0).numpy()
# 
#         plt.imshow(img_arr)
#         plt.show()

SEG_DIR = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_split_test_probmap/patches/test").expanduser()

prob_files = list((SEG_DIR).glob('*_probs.npy'))

for p in prob_files:
    seg = np.load(p)
    print(np.shape(seg))
    plt.imshow(seg, cmap = "viridis")
    plt.show()
        
