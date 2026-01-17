import nd2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

plt.close()

uw_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/uw_images")

uw_dir = uw_dir.expanduser().resolve()
        
def one_channel_mip(arr: np.array, channel: int)  -> np.ndarray:
    """
    Compute a z-stack maximum intensity projection for a given image by channel
    args:
      arr : np.ndarray
          Input array with shape (Z, C, Y, X).
      channel : int
          Channel index to use for the projection.
    return:
      np.ndarray
          2D array (Y, X) MIP for that channel.
    """
    if arr.ndim != 4:
        raise ValueError(f"Expected (Z, C, Y, X), got shape {arr.shape}")
    if not (0 <= channel < arr.shape[1]):
        raise ValueError(f"Channel {channel} is out of range for C={arr.shape[1]}")

    arr_oc = np.squeeze(arr[:, channel, :, :])
    mip = np.max(arr_oc, axis = 0)

    return mip

## FROM CHATGPT 
def normalize01(img: np.ndarray) -> np.ndarray:
    img = img.astype(float)
    vmin = img.min()
    vmax = img.max()
    if vmax == vmin:
        return np.zeros_like(img)
    return (img - vmin) / (vmax - vmin)

nd2_files = sorted([f for f in uw_dir.iterdir() if f.suffix.lower() == ".nd2"])

## image to see them all
fig, axes = plt.subplots(3, 5, figsize=(15, 3), dpi = 500)

for col, file in enumerate(nd2_files[:5]):
    arr = nd2.imread(str(file))
    print(f"DTYPE {arr.dtype}")
    print(f"MAX {np.max(arr)}")

    gfp_mip = one_channel_mip(arr, channel=0)
    mch_mip = one_channel_mip(arr, channel=1)

    gfp_norm = normalize01(gfp_mip)
    mch_norm = normalize01(mch_mip)
    rgb_mip = np.stack(
        [mch_norm, gfp_norm, np.zeros_like(gfp_norm)],
        axis=-1
    )

    # GFP
    ax_g = axes[0, col]
    ax_g.imshow(gfp_mip, cmap="gray")
    ax_g.axis("off")
    ax_g.set_title("GFP", fontsize=8)

    # mCherry
    ax_m = axes[1, col]
    ax_m.imshow(mch_mip, cmap="gray")
    ax_m.axis("off")
    ax_m.set_title("mCherry", fontsize=8)

    ax_rgb = axes[2, col]
    ax_rgb.imshow(rgb_mip, cmap="gray")
    ax_rgb.axis("off")
    ax_rgb.set_title("RGB", fontsize=8)

plt.tight_layout()
plt.show()

    
    
    
    
