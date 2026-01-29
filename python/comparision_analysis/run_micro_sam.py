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
import skimage.io as io
import torch.nn.functional as F
from skimage.segmentation import relabel_sequential
from time import gmtime, strftime
import sys
import pandas as pd
from shutil import copy2
from math import ceil
from typing import Iterable

import foundational_model_utils as found_utils ## from same directory
import train_micro_sam as trmicro
import argparse

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils
from zf_cht_cell_counter.a08_io_utils import rgb_to_one_channel

## from CHATGPT --- need something to see if i can recreate how I recreated directory 
import numpy as np
import torch
import torch.nn.functional as F
import skimage.io as io
from PIL import Image

def preprocess_like_create_micro_sam_dir(img_path, final_ph: int, rgb_to_grey: str = "pick_red"):
    """
    Returns:
      img_model: image array to pass into micro-sam (match what your training loader saw)
      img_saved: uint8 image that would be written to disk in create_micro_sam_dir
    """
    img = io.imread(img_path)

    if img.ndim == 2:
        img = img[..., None]  # H,W,1
    elif img.ndim == 3:
        pass
    else:
        raise ValueError(f"{stem}: unexpected img shape {img.shape}")
    
    if img.dtype != np.uint8:
        img_f = img.astype(np.float32)
        if img_f.max() <= 1.5:
            img_f = img_f * 255.0
        img = np.clip(img_f, 0, 255).astype(np.uint8)
    
    # --- convert to torch float for interpolation (best practice) ---
    img_t = torch.from_numpy(img).permute(2, 0, 1).contiguous().to(torch.float32) 
    
    if rgb_to_grey not in ("none", "rgb"):
        img_t = rgb_to_one_channel(img_t, rgb_to_grey)  # should return (1,H,W) float32
    
    img_t = img_t.unsqueeze(0)  # 1,C,H,W

    # --- resize ---
    # Best practice:
    # - image: bilinear (antialias not available via F.interpolate for tensors; bilinear is standard)
    # - labels: nearest
    img_up = F.interpolate(img_t, size=(final_ph, final_ph), mode="bilinear", align_corners=False)
    
    # --- back to numpy ---
    img_np = img_up.squeeze(0).cpu().numpy()  # C,H,W float32 in ~0..255
    img_np = np.clip(np.rint(img_np), 0, 255).astype(np.uint8)
    
    return img_np          


## -----------------------instance segmentation function------------------------
def run_inst_seg_dir(dir_path : Union[str, Path],
                    model_dir: Union[str, Path],
                    pred_path: Optional[Union[str, Path]] = None,
                    checkpoint_name: str = "latest.pth",
                    model_type: str = "vit_b_lm",
                    final_hw: int = 512,
                    rgb_to_grey: str = "stdgreyconv"):
    
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training
  
    dir_path = Path(dir_path).expanduser().resolve()
    assert dir_path.exists(), f"Directory: {dir_path} does not exist"
    
    model_dir = Path(model_dir).expanduser().resolve()
    assert model_dir.exists(), f"Directory: {model_dir} does not exist"

    if pred_path is not None:
        pred_path = Path(pred_path).expanduser().resolve()
        pred_path.mkdir(parents=True, exist_ok=True)
        dst_csv = pred_path / f"{model_type}_{checkpoint_name}_metrics.csv"
    else:
        dst_csv = dir_path / f"{model_type}_{checkpoint_name}_metrics.csv"

    thresholds = np.arange(0.2, 0.95, 0.05).tolist()

    imgs, seg_masks, cht_masks, img_paths, preds = [], [], [], [], []
    
    chpt_pth = Path(model_dir / "checkpoints" / checkpoint_name / "best.pt")
    assert Path(chpt_pth).exists(), f"Cannot find finetuned checkpoint: {chpt_pth}"

    dir_path = Path(dir_path).expanduser().resolve()
    stems = sorted({
        p.stem for p in dir_path.glob("*.png")
        if not p.name.endswith(("_mask.png", "_cellseg.png"))
    })
    
    predictor, segmenter = get_predictor_and_segmenter(
    model_type=model_type,
    checkpoint=str(chpt_pth),
    device=device,
    is_tiled=False,
    )

    for stem in stems:
        print(stem)
        img_path = dir_path / f"{stem}.png"
        seg_path = dir_path / f"{stem}_seg.npy"
        cht_path = dir_path / f"{stem}_mask.png"
        inst_path = dir_path / f"{stem}_inst.npy"
      
        if pred_path is not None:
            if not pred_path.exists():
                pred_path.mkdir(parents=True, exist_ok=True)
            dst_img = pred_path / f"{stem}.png"
            dst_seg = pred_path / f"{stem}_seg.npy"
            dst_cht = pred_path / f"{stem}_mask.png"
            dst_inst = pred_path / f"{stem}_inst.npy"
        else:
            dst_inst = inst_path

        # Load original so we know H,W and can save/calc metrics on original grid
        img = io.imread(img_path)
        H, W = img.shape[:2]

        if pred_path is not None:
            imageio.imwrite(str(dst_img), img)

        # preprocess exactly like training dir creation
        img_in = preprocess_like_create_micro_sam_dir(
            img_path, final_hw, rgb_to_grey=rgb_to_grey
        )

        if img_in.ndim == 3 and img_in.shape[0] in (1, 3):  # CHW -> HWC
            img_in = np.transpose(img_in, (1, 2, 0))
        if img_in.ndim == 3 and img_in.shape[2] == 1:       # HWC1 -> HW
            img_in = img_in[..., 0]

        pred = trmicro.run_automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            image=img_in,
            checkpoint_path=str(chpt_pth),
            model_type=model_type,
            device=device,
        )

        # pred is on (final_hw, final_hw) grid -> resize back to original patch size
        pred_t  = torch.from_numpy(pred.astype(np.float32))[None, None]  # 1,1,h,w
        pred_dn = F.interpolate(pred_t, size=(H, W), mode='nearest')
        pred_np = pred_dn.squeeze(0).squeeze(0).cpu().numpy().astype(np.int32)

        np.save(str(dst_inst), pred_np.astype(np.int32, copy=False))
        
        if seg_path.exists() and cht_path.exists():
            seg = np.load(seg_path, allow_pickle=True)
            cht = (io.imread(cht_path) > 0).astype(np.uint8) # binary 0/1
            assert seg.shape[:2] == (H, W) and cht.shape[:2] == (H, W), \
            f"{seg_path.stem}: dims mismatch img{img.shape} seg{seg.shape} cht{cht.shape}"
            preds.append(pred_np.astype(np.int32, copy=False))
            imgs.append(img) 
            seg_masks.append(seg) 
            cht_masks.append(cht) 
            img_paths.append(str(img_path))
                
            if (pred_path is not None) and (seg is not None) and (cht is not None):
                imageio.imwrite(str(dst_cht), cht*255)
                np.save(str(dst_seg), seg)

    if preds and imgs and seg_masks and cht_masks and img_paths: 
        med_cell_area, ninety_five_perc_area = utils.calc_med_cell_p95(mask=seg_masks,
                                                               med_cell_area=9,
                                                               ninety_five_perc_area=14)
        inst_df, mean, ninety =  utils.compare_instance_seg(y_pred = preds, 
                                                           img = imgs, 
                                                           mask = seg_masks, 
                                                           image_path = img_paths, 
                                                           cht_binary = cht_masks, 
                                                           thresholds = thresholds, 
                                                           epoch = 0, 
                                                           train_test = "test",
                                                           cellprob_thresholds = None,
                                                           med_cell_area=med_cell_area, 
                                                           ninety_five_perc_area=ninety_five_perc_area,
                                                           save_prob_maps = False,
                                                           save_fps_dir = None
                                                           )
        inst_df.to_csv(dst_csv, index = False)

## -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run a pre-trained model to quantify the number of HSPCs in a given CHT image')
    parser.add_argument('--dir_path', metavar='image_directory', type=str, default=Path.cwd(),
                        help='Image directory: All images in this directory will be evaluated')
    parser.add_argument('--pred_path', metavar='image_directory', type=str, default=None,
                        help='Optional Directory to save predictions + images')
    parser.add_argument('--model_dir', metavar='mdir', type=str, default=Path.cwd() / "models",
                        help='''Model directory: has two important checkpoint paths:
                                  - model_dir / "checkpoints" / checkpoint_name / "latest.pt"
                                  - model_dir / "checkpoints" / checkpoint_name / "best.pt"
                            ''')
    parser.add_argument('--checkpoint_name', metavar='ckpt', type=str, default="best.pth",
                        help="Checkpoint name -- look at model_dir arg to find format")
    parser.add_argument('--model_type', metavar='starting micro-sam model', type=str, default="vit_b_lm",
                        help='''
                        LM Generalist Models (for Light Microscopy)
                            vit_l_lm             Large Vision Transformer (ViT-L) LM generalist
                            vit_b_lm             Base Vision Transformer (ViT-B) LM generalist
                            vit_t_lm             Tiny Vision Transformer (ViT-T) LM generalist (MobileSAM-based)
                        
                        EM Organelle Models (for Electron Microscopy / Organelle Segmentation)
                            vit_l_em_organelles  Large ViT, EM organelle specialist
                            vit_b_em_organelles  Base ViT, EM organelle specialist
                            vit_t_em_organelles  Tiny ViT, EM organelle specialist (MobileSAM-based)
                        
                        Histopathology Models
                            vit_b_histopathology Base ViT, histopathology specialist
                            vit_l_histopathology Large ViT, histopathology specialist
                            vit_h_histopathology Huge ViT, histopathology specialist
                            ''')
    parser.add_argument('--final_hw', metavar='scale', type=int, default=512,
                        help='Size of image increase i.e. (final_hw = 512) therefore (512,512)')
    parser.add_argument(
        '--rgb_to_grey',
        choices=['rgb', 'none','stdgreyconv', 'auto', 'pick_red', 'pick_green', 'pick_blue'],
        default='pick_red',
        help='Color handling: rgb=3ch; stdgreyconv=fixed 0.299/0.587/0.114; default = pick_red -- just run on first channel.'
    )
    return parser

### ------------------------ command-line tool ------------------------------- 
def cli(args: argparse.Namespace):
  
    run_inst_seg_dir(dir_path = args.dir_path,
                          model_dir = args.model_dir,
                          pred_path = args.pred_path,
                          checkpoint_name = args.checkpoint_name,
                          model_type = args.model_type,
                          final_hw = args.final_hw,
                          rgb_to_grey = args.rgb_to_grey)
                          
    return 0 ## ensures ran               

  
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

### supports both main function and and python - .py running 
if __name__ == "__main__":
    raise SystemExit(main())
  
