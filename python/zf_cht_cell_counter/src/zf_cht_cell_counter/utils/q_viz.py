from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from zf_cht_cell_counter.utils.image_io import load_image_dynamic

nd2_path = Path(
    "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/uw_images/10.10.25_1_adrb3a-hetxhom_3dpf_CD41-Gfp_flk-mCherry.nd2"
).expanduser()

out_path = Path("nd2_preview.png")

arr, ext = load_image_dynamic(
    path=nd2_path,
    nd2_rgb_index="GR",
    dtype=np.uint8,
    prefer_norm_npy=False,
    nd2_channel="RGB",
    rgb_to_grey="pick_red",
    squeeze=True,
)

print(arr.shape, arr.dtype, arr.min(), arr.max())

plt.figure(figsize=(6, 6))

if arr.ndim == 2:
    plt.imshow(arr)

elif arr.ndim == 3 and arr.shape[0] in [1, 2, 3, 4]:
    if arr.shape[0] == 1:
        plt.imshow(arr[0], cmap="gray")
    else:
        img = np.moveaxis(arr[:3], 0, -1)
        plt.imshow(img)

elif arr.ndim == 3 and arr.shape[-1] in [1, 2, 3, 4]:
    if arr.shape[-1] == 1:
        plt.imshow(arr[..., 0], cmap="gray")
    else:
        plt.imshow(arr[..., :3])

else:
    raise ValueError(f"Not sure how to visualize array with shape {arr.shape}")

plt.axis("off")
plt.tight_layout()
plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0)
plt.close()

print(f"Saved preview to: {out_path.resolve()}")
