from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

npy_path = Path(
    "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/temporary_test_dir/uw_images/train_run_4/patches/train/10.10.25_1_adrb3a-hetxhom_3dpf_CD41-Gfp_flk-mCherry_p02.npy"
).expanduser()

arr = np.load(npy_path)

print(arr.shape, arr.dtype, arr.min(), arr.max())

plt.figure(figsize=(6, 6))

# If 2D: grayscale image
if arr.ndim == 2:
    plt.imshow(arr, cmap="gray")

# If channel-first, e.g. (C, H, W)
elif arr.ndim == 3 and arr.shape[0] in [1, 2, 3, 4]:
    if arr.shape[0] == 1:
        plt.imshow(arr[0], cmap="gray")
    else:
        img = np.moveaxis(arr[:3], 0, -1)  # C,H,W -> H,W,C
        plt.imshow(img)

# If channel-last, e.g. (H, W, C)
elif arr.ndim == 3 and arr.shape[-1] in [1, 2, 3, 4]:
    if arr.shape[-1] == 1:
        plt.imshow(arr[..., 0], cmap="gray")
    else:
        plt.imshow(arr[..., :3])

else:
    raise ValueError(f"Not sure how to visualize array with shape {arr.shape}")

plt.axis("off")
plt.show()
