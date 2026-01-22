import os
## FROM OUT DIRECTORY
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter.a02_dataset_transformations import path_to_np_rgbconv

nd2_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/uw_images")
out_dir = os.path.expanduser("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/labelled/uw_images")

utils.export_nd2_channel_mips(
    nd2_dir = nd2_dir,
    out_dir = out_dir
    )
