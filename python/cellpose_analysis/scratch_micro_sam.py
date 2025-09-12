## training same combined data on micro-sam finetuned model 
## CONDA ENV -- micro-sam_env --- just ran -- conda install -c conda-forge micro_sam
## source:: https://github.com/computational-cell-analytics/micro-sam/blob/master/notebooks/sam_finetuning.ipynb

## scatch for stardist training -- uses tensorflow and conda-env stardist_env
import warnings
warnings.filterwarnings("ignore")
import os
from glob import glob
from IPython.display import FileLink
from typing import Union, Tuple, Optional

import numpy as np
import imageio.v3 as imageio
from matplotlib import pyplot as plt
from skimage.measure import label as connected_components

import torch

from torch_em.util.debug import check_loader
from torch_em.data import MinInstanceSampler
from torch_em.util.util import get_random_colors

import micro_sam.training as sam_training
from micro_sam.sample_data import fetch_tracking_example_data, fetch_tracking_segmentation_data
from micro_sam.automatic_segmentation import get_predictor_and_segmenter, automatic_instance_segmentation

## start of our specific imports
from pathlib import Path
from PIL import Image 
##import foundational_model_utils as found_utils ## from same directory

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
##from zf_cht_cell_counter import a04_utils as utils


## ALL OF THE VARIABLES THAT NEED TO BE DECLARED -----------------------------          
  ## this TRUE for a quick_demo
quick_demo = False
  ## this is TRUE if want to first train on pretrained database of fluro images
pretrained = True
  
  ## declaring names
model_name = "stardist_vers_fluo_finetune"  
starting_stardist_model = "2D_versatile_fluo"

  ## where output csv is saved
output_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
  ## where models with save
model_dir = "/workspace/ai_imaging_models/models/stardist"

## BELOW IS TO CHECK IF DTYPE IS CORRECT IMGS:unit8, MASK: int32
# ex_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/example_imgs_sam"
# ex_dir = Path(ex_dir).expanduser().resolve()
# ex_dir.mkdir(parents=True, exist_ok=True)
# DATA_FOLDER = os.path.join(ex_dir, "data")
# os.makedirs(DATA_FOLDER, exist_ok=True)
# # This will download the image and segmentation data for training.
# image_dir = fetch_tracking_example_data(DATA_FOLDER)
# segmentation_dir = fetch_tracking_segmentation_data(DATA_FOLDER)
# img_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/example_imgs_sam/data/DIC-C2DH-HeLa.zip.unzip/DIC-C2DH-HeLa/01"
# mask_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/example_imgs_sam/data/hela-ctc-01-gt.zip.unzip/masks"
# def print_all_fast(dirr):
#     dirr = str(Path(dirr).expanduser().resolve())
#     dirr_terms = os.listdir(dirr)
#     for file in dirr_terms:
#         if file.endswith(".tif"):
#             img = Image.open(os.path.join(dirr, file))
#             arr = np.array(img)
#             print(f"{np.min(arr)}:min, {np.max(arr)}:max, {arr.dtype}:dtype")
#             
# print_all_fast(img_dir)
# print_all_fast(mask_dir)

  ## keyence directory
keyence_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations"
  ## chem screen directory
chemscreen_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root"

## images are (128,128) so now training on larger ROI (256, 256) images
scale_factor = int(2)
patch_height = int(124)

def create_micro_sam_dir(
    original_dir: str,
    dest_dir: str = "micro_sam_comb_training",
    partition: list = ["train", "test", "validation"],
    scale_factor: int = 4),
    as_gray: bool = True):
    
    ## create directories
    source_dir = Path(original_dir).expanduser().resolve()
    dest_dir = Path(dest_dir)
    masks_dir = dest_dir / "masks"
    images_dir = dest_dir / "images"
    masks_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    for split in partition:
        split_img_dir = 
        split_msk_dir = dest_root / split / "masks"
        (dest_root / split / "image").mkdir(parents=True, exist_ok=True)
        (dest_root / split / "seg_mask").mkdir(parents=True, exist_ok=True)
        (dest_root / split / "cht_mask").mkdir(parents=True, exist_ok=True)

        search_dir = source_dir / split
        files = list(search_dir.rglob("*.png"))
        img_stems = {
            p.stem
            for p in files
            if not p.stem.endswith("_mask") and not p.stem.endswith("seg") and p.suffix == ".png"
        }
        mask_stems = {
            p.stem
            for p in files
            if p.stem.endswith("_mask") and not p.stem.endswith("_seg") and p.suffix  == ".png"
        }
        seg_stems = {
            p.stem
            for p in files
            if not p.stem.endswith("_mask") and  p.stem.endswith("_seg") and p.suffix == ".npy"
        }
        complete_stems = img_stems & mask_stems & seg_stems
        for stem in complete_stems:
            image = source_dir / split / f"{stem}.png"
            mask = source_dir / split / f"{stem}_mask.png"
            seg_npy = source_dir / split / f"{stem}_seg.npy"
            if image.exists() and mask.exists() and seg_npy.exists():
                    img = io.imread(image) # Convert PNG to numpy array
                    sp = np.load(seg_npy, allow_pickle=True)
                    msk = io.imread(mask)
                    cht_mask = (msk / 255.0).astype(int)
                    if float(scale_factor) != 1.0:
                        # To NCHW
                        img_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)  # 1xCxHxW, float32
                        seg_t = torch.from_numpy(sp).unsqueeze(0).unsqueeze(0).to(dtype=torch.int16)  # 1x1xHxW
                        msk_t = torch.from_numpy(cht_mask).unsqueeze(0).unsqueeze(0).to(dtype=torch.int16)  # 1x1xHxW
            
                        # interpolation
                        img_up = F.interpolate(img_t, scale_factor=scale_factor, mode='bilinear', align_corners=False)
                        seg_up = F.interpolate(seg_t.float(), scale_factor=scale_factor, mode='nearest')
                        msk_up = F.interpolate(msk_t.float(), scale_factor=scale_factor, mode='nearest')
            
                        # back to numpy
                        img_tp = img_up.squeeze(0).numpy()         
                        seg_nump = seg_up.squeeze(0).squeeze(0).numpy().round().astype(np.int32)  # H'xW'
                        cht_mask = msk_up.squeeze(0).squeeze(0).numpy().round().astype(np.int32)  # H'xW'
                    else:
                        # just transpose to CHW now
                        img_tp = np.transpose(img, (2, 0, 1))  # CxHxW
                    
                    if as_gray:
                        img_tp_rescale = found_utils.to_grayscale(img_tp)
                    else:    
                        ## converting to float32 per cellpose documentation 
                        img_tp_rescale = img_tp.astype(np.float32) / 255.0
                    print(f"Shape of image {i}: {img_tp_rescale.shape}")
                    print(f"n pix of image {i}: {np.max(img_tp_rescale)}")
                    new_img_path = str(dest_dir / split / "image" /  f"{stem}.png")
                    new_seg_path = str(dest_dir / split "seg_mask" / f"{stem}_seg.png")
                    new_cht_path = str(dest_dir / split / "cht_mask" / f"{stem}_mask.png")
                    img_png = Image.fromarray(img_tp_rescale)
                    img_png.save(new_img_path)
                    sp_png = Image.fromarray(seg_nump)
                    sp_png.save(new_seg_path)
                    cht_png = Image.fromarray(cht_mask)
                    cht_png.save(new_cht_path)
                
                

# ##  -----------------------END OF VARIABLE DECLARATION -------------------------
# 
# #   ## creating directories for each group
# # training_groups = found_utils.create_crop_image_folders(smaller_dir = keyence_dir,
# #                                                         larger_dir =  chemscreen_dir,
# #                                                         desired_ph = patch_height,
# #                                                         folder_name_prefix = "fitting",
# #                                                         combined_name = "combined", 
# #                                                         perc_test = 0.1,
# #                                                         perc_val = 0.1)
#   ## b/c above operation has already been done once
# training_groups = ["/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root", 
# "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_tail_image_annotations",
# "/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_chem_screen_temp_root"
# ]
# 
# if len(training_groups) == 2:
#     small_dir, large_dir = training_groups
# elif len(training_groups) == 3:
#     combined_dir, small_dir, large_dir = training_groups
# else:
#     raise ValueError(f"length of output ({len(training_groups)}) of create_crop_image_folders must be 2 or 3")
# 
#   ## to load into python objects
# train_dir = os.path.join(combined_dir, "patches", "train")
# test_dir = os.path.join(combined_dir, "patches", "test")
# val_dir = os.path.join(combined_dir, "patches", "validation")
# tr_roots, tr_data, tr_labels, tr_mask_data = found_utils.label_data_extract_patch(train_dir, scale_factor = scale_factor, as_gray = True)
# test_roots, test_data, test_labels, test_mask_data = found_utils.label_data_extract_patch(test_dir, scale_factor = scale_factor, as_gray = True)
# val_roots, val_data, val_labels, val_mask_data = found_utils.label_data_extract_patch(val_dir, scale_factor = scale_factor, as_gray = True)
# 
#   ## ensure that we have the right data type and relabelled for seg_npy instance seg
# tr_labels = found_utils.relabel_seg(tr_labels)
# test_labels = found_utils.relabel_seg(test_labels)
# val_labels = found_utils.relabel_seg(val_labels)

