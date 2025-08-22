from pathlib import Path
from PIL import Image

def create_stack_img(img_png_path, down_path="stitched", cell_seg_ext="_cellseg.png", layout="h", gap=5):
    """
    Open an image and its corresponding cell-segmentation image (same name + cell_seg_ext)
    located in p.parent/down_path, and return a stacked PIL.Image.

    No resizing. Adds black padding so both images keep original size.
    Includes a gap (in pixels) between the two images.
    layout: "h" (side-by-side) or "v" (top-to-bottom)
    """
    p = Path(img_png_path)

    if not p.exists():
        raise FileNotFoundError(f"Base image not found: {p}")

    cell_seg_path = p.parent / down_path / f"{p.stem}{cell_seg_ext}"
    if not cell_seg_path.exists():
        raise FileNotFoundError(f"Cell-seg image not found: {cell_seg_path}")

    full_img = Image.open(p).convert("RGB")
    cell_seg = Image.open(cell_seg_path).convert("RGB")

    w1, h1 = full_img.size
    w2, h2 = cell_seg.size
    
    canvas_w = max(w1, w2)
    canvas_h = h1 + gap + h2
    stacked = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    x1 = (canvas_w - w1) // 2
    x2 = (canvas_w - w2) // 2
    stacked.paste(full_img, (x1, 0))
    stacked.paste(cell_seg, (x2, h1 + gap))

    return stacked
  
g = create_stack_img(os.path.join(interest_dir, "C10_0.37037uM_ibrutinib_20x_11082024_red.png"), down_path = "stitched", gap=5)
g.show()
