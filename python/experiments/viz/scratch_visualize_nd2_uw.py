import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from zf_cht_cell_counter.utils.nd2_io import export_nd2_channel_mips

uw_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/uw_images").expanduser().resolve()
out_dir = uw_dir.parent / "uw_image_mips"

export_nd2_channel_mips(nd2_dir=uw_dir, out_dir=out_dir, nd2_rgb_index="GR", bit_depth=2, verbose=True, save_rgb_u8=True)

    
    
    
