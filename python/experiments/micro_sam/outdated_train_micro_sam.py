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
import imageio.v3 as imageio
import numpy as np
import imageio.v3 as imageio
from matplotlib import pyplot as plt
from skimage.measure import label as connected_components

import torch

from torch_em.util.debug import check_loader
from torch_em.data import MinInstanceSampler
from torch_em.util.util import get_random_colors

import micro_sam.training as sam_training
from micro_sam.sample_data import fetch_tracking_example_data, fetch_tracking_segmentation_data, to_ais_format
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
from shutil import copy2, rmtree 
from math import ceil
from typing import Iterable

import foundational_model_utils as found_utils ## from same directory
import argparse

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "zf_cht_cell_counter", "src"))
sys.path.insert(0, src_path)
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.utils.image_io import rgb_to_one_channel

def remove_empty_instance_labels(seg_dir: Union[str, Path], img_dir: Union[str, Path], suffix="_seg.tif"):
    seg_dir = Path(seg_dir)
    img_dir = Path(img_dir)

    removed = 0
    for seg_path in sorted(seg_dir.glob(f"*{suffix}")):
        seg = imageio.imread(seg_path)
        if int(np.max(seg)) == 0:
            # delete seg & matching raw image so the dataset stays paired
            stem = seg_path.name.replace(suffix, "")
            raw_path = img_dir / f"{stem}.png"
            seg_path.unlink(missing_ok=True)
            raw_path.unlink(missing_ok=True)
            removed += 1
    print(f"[INFO] removed {removed} empty instance-label pairs from {seg_dir}")

def create_micro_sam_dir(
    original_dir: str,
    final_ph: int, 
    dest_dir_name: str = "micro_sam_comb_training",
    partition: list = ["train", "test", "validation"],
    rgb_to_grey: str = "pick_red"):
    
    ## create directories
    source_dir = Path(original_dir).expanduser().resolve()
    dest_dir = Path( source_dir.parents[1] / dest_dir_name) ## placing at grandparent root
    
    if dest_dir.exists():
        rmtree(dest_dir) 

    for split in partition:
        (dest_dir / split / "image").mkdir(parents=True, exist_ok=True)
        (dest_dir / split / "seg_mask").mkdir(parents=True, exist_ok=True)
        (dest_dir / split / "cht_mask").mkdir(parents=True, exist_ok=True)

        search_dir = source_dir / split
        img_files = list(search_dir.rglob("*.png"))
        seg_files = list(search_dir.rglob("*_seg.npy"))

        def base_from_mask(p: Path) -> str:
            # "foo_mask.png" -> "foo"
            return p.stem[:-5] if p.stem.endswith("_mask") else p.stem
        
        def base_from_seg(p: Path) -> str:
            # "foo_seg.npy" -> "foo"
            return p.stem[:-4] if p.stem.endswith("_seg") else p.stem
        
        img_map  = {p.stem: p for p in img_files if not p.stem.endswith("_mask") and not p.stem.endswith("_cellseg")}
        mask_map = {base_from_mask(p): p for p in img_files if p.stem.endswith("_mask")}
        seg_map  = {base_from_seg(p): p for p in seg_files}
        
        complete = sorted(set(img_map) & set(mask_map) & set(seg_map))
        print(f"{split}: {len(complete)} training patches")

        for stem in complete:
            image = img_map[stem]
            mask  = mask_map[stem]
            seg_npy = seg_map[stem]        
            if image.exists() and mask.exists() and seg_npy.exists():
                img = io.imread(image)
                sp  = np.load(seg_npy).astype(np.int32, copy=False)
                
                if sp.max() == 0 or np.count_nonzero(sp) == 0:
                    continue
                
                msk = io.imread(mask)
                cht_mask = (msk > 0).astype(np.uint8)  # binary 0/1
                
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
                # --- labels/masks to torch ---
                # IMPORTANT: labels should be nearest neighbor only
                seg_t = torch.from_numpy(sp).unsqueeze(0).unsqueeze(0).to(torch.int64)       # 1,1,H,W
                cht_t = torch.from_numpy(cht_mask).unsqueeze(0).unsqueeze(0).to(torch.uint8) # 1,1,H,W
                
                # --- resize ---
                # Best practice:
                # - image: bilinear (antialias not available via F.interpolate for tensors; bilinear is standard)
                # - labels: nearest
                img_up = F.interpolate(img_t, size=(final_ph, final_ph), mode="bilinear", align_corners=False)
                
                # keep labels integer-safe
                seg_up = F.interpolate(seg_t.to(torch.float32), size=(final_ph, final_ph), mode="nearest").to(torch.int64)
                cht_up = F.interpolate(cht_t.to(torch.float32), size=(final_ph, final_ph), mode="nearest")
                
                # --- back to numpy ---
                img_np = img_up.squeeze(0).cpu().numpy()  # C,H,W float32 in ~0..255
                img_np = np.clip(np.rint(img_np), 0, 255).astype(np.uint8)
                
                seg_np = seg_up.squeeze().cpu().numpy().astype(np.int32, copy=False)
                seg_np, _, _ = relabel_sequential(seg_np)
                
                assert seg_np.ndim == 2, f"{stem}: seg is not 2D, got {seg_np.shape}"
                # re-check in case resizing produced empties (rare, but safe)
                if seg_np.max() == 0 or np.count_nonzero(seg_np) == 0:
                    continue
                
                cht_np = (cht_up.squeeze(0).squeeze(0).cpu().numpy() > 0.5).astype(np.uint8) 
                
                # --- save outputs ---
                new_img_path = dest_dir / split / "image" / f"{stem}.png"
                new_seg_path = dest_dir / split / "seg_mask" / f"{stem}_seg.tif"
                new_cht_path = dest_dir / split / "cht_mask" / f"{stem}_mask.png"
                
                if img_np.shape[0] == 1:
                    Image.fromarray(img_np[0], mode="L").save(new_img_path)
                else:
                    img_hwc = np.transpose(img_np, (1, 2, 0))
                    Image.fromarray(img_hwc).save(new_img_path)
                
                if seg_np.max() <= np.iinfo(np.uint16).max:
                    seg_np = seg_np.astype(np.uint16, copy=False)
                else:
                    seg_np = seg_np.astype(np.uint32, copy=False)
                imageio.imwrite(new_seg_path, seg_np)
                
                Image.fromarray((cht_np * 255).astype(np.uint8)).save(new_cht_path)
                
    return dest_dir                    
## -----------------------from micro-sam notebook ------------------------------
def run_automatic_instance_segmentation(
    image: np.ndarray,
    checkpoint_path: Union[os.PathLike ,str],
    model_type: str = "vit_b_lm",
    device: Optional[Union[str, torch.device]] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
    predictor=None, 
    segmenter=None,
):
    """Automatic Instance Segmentation (AIS) by training an additional instance decoder in SAM.

    NOTE: AIS is supported only for `µsam` models.

    Args:
        image: The input image.
        checkpoint_path: The path to stored checkpoints.
        model_type: The choice of the `µsam` model.
        device: The device to run the model inference.
        tile_shape: The tile shape for tiling-based segmentation.
        halo: The overlap shape on each side per tile for stitching the segmented tiles.

    Returns:
        The instance segmentation.
    """
    # 'predictor' and 'segmenter' to perform automatic instance segmentation.
    if predictor is None or segmenter is None:
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=model_type,  # choice of SAModel
            checkpoint=checkpoint_path,  # overwrite to pass your own finetuned model.
            device=device,  # the device to run the model inference.
            is_tiled=(tile_shape is not None),  # whether to run automatic segmentation.
        )

    #  the instance segmentation for the given image.
    prediction = automatic_instance_segmentation(
        predictor=predictor,  # the predictor for the Segment Anything model.
        segmenter=segmenter,  # the segmenter class responsible for generating predictions.
        input_path=image,  # the filepath to image or the input array for automatic segmentation.
        ndim=2,  # the number of input dimensions.
        tile_shape=tile_shape,  # the tile shape for tiling-based prediction.
        halo=halo,  # the overlap shape for tiling-based prediction.
    )

    return prediction

## -----------------------instance segmentation function------------------------
def inst_seg_dir_wise(dir_path: Union[str, Path],
                      epoch: int = 0, 
                      checkpoint_path: str = "latest.pt",
                      model_type: str = "vit_b_lm",
                      device: str = "cuda",
                      thresholds: Optional[Iterable[float]] = None):  

    predictor, segmenter = get_predictor_and_segmenter(
    model_type=model_type,
    checkpoint=str(checkpoint_path),
    device=device,
    is_tiled=False,
    )
      
    dir_path = Path(dir_path).expanduser().resolve()
    assert dir_path.exists(), f"Directory: {dir_path} does not exist"
    img_dir = dir_path / "image"
    seg_dir = dir_path / "seg_mask"
    cht_dir = dir_path / "cht_mask"

    if thresholds is None:
        thresholds = [0.5] # default
    else:
        thresholds = [float(t) for t in thresholds]

    imgs, seg_masks, cht_masks, img_paths, preds = [], [], [], [], []
    assert Path(checkpoint_path).exists(), f"Cannot find finetuned checkpoint: {checkpoint_path}"

    dir_path = Path(dir_path).expanduser().resolve()
    stems = sorted({p.stem for p in img_dir.rglob("*.png") if not p.stem.endswith(("_mask", "_seg"))})
    for stem in stems:
        print(stem)
        img_path = img_dir / f"{stem}.png"
        seg_path = seg_dir / f"{stem}_seg.tif"
        cht_path = cht_dir / f"{stem}_mask.png"
        if not (img_path.exists() and seg_path.exists() and cht_path.exists()):
            if not img_path.exists():
                print(f"IMAGE {img_path} does not exist")
            if not seg_path.exists():
                print(f"SEGPATH {seg_path} does not exist")
            if not cht_path.exists():
                print(f"CHTPATH {cht_path} does not exist")
            continue 
          
        img = io.imread(img_path)
        seg = imageio.imread(seg_path)
        cht = (io.imread(cht_path) > 0).astype(np.uint8) # binary 0/1
        H, W = img.shape[:2]
        assert seg.shape[:2] == (H, W) and cht.shape[:2] == (H, W), \
        f"{stem}: dims mismatch img{img.shape} seg{seg.shape} cht{cht.shape}"
        pred = run_automatic_instance_segmentation(
            predictor=predictor,
            segmenter=segmenter,
            image=to_ais_format(img),
            checkpoint_path=str(checkpoint_path),
            model_type=model_type,
            device=device,
        )
        ## asserting correct type!!
        pred = pred.astype(np.int32, copy=False)
        pred, _, _ = relabel_sequential(pred)
        
        seg = seg.astype(np.int32, copy=False)
        seg, _, _ = relabel_sequential(seg)
        preds.append(pred.astype(np.int32, copy=False))
        imgs.append(img) 
        seg_masks.append(seg) 
        cht_masks.append(cht) 
        img_paths.append(str(img_path))
            
    assert len(imgs) > 0, f"No samples found in {dir_path}"
    assert len(imgs) == len(seg_masks) == len(cht_masks) == len(preds) == len(img_paths), \
        f"len mismatch: imgs {len(imgs)} segs {len(seg_masks)} chts {len(cht_masks)} preds {len(preds)} paths {len(img_paths)}"
    ## comparing instance segmentation at I.O.U >= 0.5
    med_cell_area, ninety_five_perc_area = calc_med_cell_p95(mask=seg_masks,
                                                                   med_cell_area=9,
                                                                   ninety_five_perc_area=14)
    inst_df, mean, ninety =  compare_instance_seg(y_pred = preds, 
                                                       img = imgs, 
                                                       mask = seg_masks, 
                                                       image_path = img_paths, 
                                                       cht_binary = cht_masks, 
                                                       thresholds = thresholds, 
                                                       epoch = epoch, 
                                                       train_test = "test",
                                                       cellprob_thresholds = None,
                                                       med_cell_area=med_cell_area, 
                                                       ninety_five_perc_area=ninety_five_perc_area, 
                                                       save_prob_maps = False,
                                                       save_fps_dir = None
                                                       )
    return inst_df
## -----------------------------------------------------------------------------
##---------------------------micro-sam epoch loop ------------------------------
def microsam_epoch_loop(model_dir: str,
                        output_dir: str,
                        train_loader,
                        test_loader,
                        test_dir: Optional[str] = None,
                        val_dir: Optional[str] = None,
                        checkpoint_name: str = "ckpt",
                        model_type: str = "vit_b_lm",
                        n_objects_per_batch: int = 5,
                        max_epochs: int = 500,
                        epoch_interval: int = 10,
                        f_one_nonimprove: int = 50,
                        tolerance: float = 0.01,
                        train_instance_segmentation: bool = True
                        ):
    '''
    args:
      model_dir: directory for checkpoints
      output_dir: directory for saving CSV metric outputs
      train_loader: training dataset loader
      test_loader: test dataset loader
      test_dir: folder containing test images to evaluate on after each interval
      val_dir: folder containing validation images for final evaluation (optional)
      checkpoint_name: name for checkpoint subfolder
      model_type: SAM backbone variant
      n_objects_per_batch: number of masks sampled per training batch
      max_epochs: total epochs before forced stop
      epoch_interval: number of epochs between metric checks
      f_one_nonimprove: patience for early stopping (in epochs)
      tolerance: minimal F1 improvement needed to reset patience
    returns:
      model: returns stardist model so do not have to reload for validation images
      comb_df (pd array): instance segmentation dataframe
    '''    
    ## need date 
    mdy = strftime("%m%d%Y", gmtime()) 
    ## actual intervals of our epochs                      
    epochs = range(epoch_interval, (max_epochs+1), epoch_interval)
    model_dir = Path(model_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    test_path = output_dir / f"test_start_{model_type}_{mdy}_ap_metrics.csv"
    val_path = output_dir / f"val_start_{model_type}_{mdy}_ap_metrics.csv"
    max_f1 = float(0)
    ## number of intervals for stopping
    temperance = ceil(f_one_nonimprove / epoch_interval)
    non_improve = int(0) ## counter for non improvement at epoch intervals
    inst_dfs = [] ## collecting all interval instance seg 
    ckpt_dir = model_dir / "checkpoints" / checkpoint_name
    latest_weights = ckpt_dir / "latest.pt"
    best_weights   = ckpt_dir / "best.pt"

    ## declaring device 
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training

    ## iterate through each needed epoch
    for ep in epochs:
        if ep == epoch_interval:
            chpt_pth = None
        else:
            chpt_pth = str(model_dir / "checkpoints" / checkpoint_name / "latest.pt")

        ## run training
        sam_training.train_sam(
            name=checkpoint_name,
            save_root=model_dir,
            model_type=model_type,
            train_loader=train_loader,
            val_loader=test_loader,
            n_epochs=epoch_interval,
            checkpoint_path = chpt_pth,
            n_objects_per_batch=n_objects_per_batch,
            with_segmentation_decoder=train_instance_segmentation,
            device=device
        )
        inst_df = inst_seg_dir_wise(dir_path = test_dir, 
                                    epoch = ep, 
                                    checkpoint_path = str(model_dir / "checkpoints" / checkpoint_name / "latest.pt"), 
                                    model_type = model_type,
                                    device = device,
                                    thresholds = [0.25, 0.50, 0.75])  

        inst_dfs.append(inst_df) ## add in stats from instance seg 
        tot_tp = inst_df["tp"].sum()
        tot_fp = inst_df["fp"].sum()
        tot_fn = inst_df["fn"].sum()
        tot_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0
        tot_recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0
        tot_f1 = (2*tot_prec*tot_recall) / (tot_prec+tot_recall) if  (tot_prec+tot_recall) > 0 else 0
        print(f"Epoch {ep}: Test Images - AP = {tot_prec:.3f}, Recall = {tot_recall:.3f}, F1 = {tot_f1:.3f}")
        if tot_f1 > (max_f1 + tolerance):
            non_improve = 0
            max_f1 = tot_f1
            if latest_weights.exists():
                copy2(latest_weights, best_weights)
                print(f"New best checkpoint saved: {best_weights}")
        else:
            non_improve += 1
            if non_improve >= temperance:
                if val_dir is not None:
                    print(f"Early stopping at epoch {ep} (F1 = {tot_f1}) (no F1 improvement for {temperance} checks).")
                    test_df = pd.concat(inst_dfs, axis = 0)
                    test_df.to_csv(test_path)
                    val_df =inst_seg_dir_wise(dir_path = val_dir, 
                                              epoch = ep, 
                                              checkpoint_path = str(model_dir / "checkpoints" / checkpoint_name / "best.pt"), 
                                              model_type = model_type,
                                              device = device,
                                              thresholds = np.arange(0.2, 0.95, 0.05).tolist())  
                    val_df.to_csv(val_path)
                return ## stop training    
              
    print(f"Full training to epoch {ep} Test :(F1 = {tot_f1})")
    test_df = pd.concat(inst_dfs, axis=0) ## if runs to max epoch
    test_df.to_csv(test_path, index=False)
    if val_dir is not None:
        val_df =inst_seg_dir_wise(dir_path = val_dir, 
                                  epoch = ep, 
                                  checkpoint_path = str(model_dir / "checkpoints" / checkpoint_name / "best.pt"), 
                                  model_type = model_type,
                                  device = device,
                                  thresholds = np.arange(0.2, 0.95, 0.05).tolist())  
        val_df.to_csv(val_path)

## -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Run a pre-trained model to quantify the number of HSPCs in a given CHT image')
    parser.add_argument('--original_dir', metavar='image_directory', type=str, default=str(Path.cwd()),
                        help='Image directory: All images in this directory will be evaluated')
    parser.add_argument('--model_dir', metavar='mdir', type=str, default=str(Path.cwd() / "models"),
                        help='''Model directory: has two important checkpoint paths:
                                  - model_dir / "checkpoints" / checkpoint_name / "latest.pt"
                                  - model_dir / "checkpoints" / checkpoint_name / "best.pt"
                            ''')
    parser.add_argument('--output_dir', metavar='odir', type=str, default=str(Path.cwd() / "output"),
                        help='Output directory: Where metrics .csv will be saved')
    parser.add_argument('--dest_dir_name', metavar='name_new_directory', type=str, default="microsam_imgs",
                        help='''New directory where new images will be copied and follow format:
                                train/image/img_1.png
                                test/cht_mask/img_1_mask.png
                                validation/seg_mask/img_1_seg.tif
                                ''')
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
    parser.add_argument('--patch_shape', metavar='ps', type=int, default=512, help='Resized patches for micro-sam: def 512 to match micro-sam image size + cell size')
    parser.add_argument('--batch_size', type=int, default=3,
                        help='Batch size used for predictions - Larger batch sizes increase speed but need greater GPU availability')
    parser.add_argument('--f_one_nonimprove', metavar='non_improving_epochs_allowed', type=int, default=50,
                        help='Number of epochs that training loop will run with no improvement in test image loss value')
    parser.add_argument('--n_objects_per_batch', metavar='# of augmentations per training image', type=int, default=5,
                        help='Number of augmented images generated per training full fish image -- default 5')
    parser.add_argument('--max_epochs', type=int, default=500,
                        help='max # of epochs allowed in training')
    parser.add_argument('--epoch_interval', type=int, default=10,
                        help='# of epochs between instance segmentation metrics analysis')
    parser.add_argument('--print_imgs', type=bool, default=False,
                        help='only interactive -- print example of train/test loaders')
    parser.add_argument('--train_instance_segmentation', type=bool, default=True,
                        help='True if looking to complete instance segmentation')
    parser.add_argument(
        '--rgb_to_grey',
        choices=['rgb', 'none','stdgreyconv', 'auto', 'pick_red', 'pick_green', 'pick_blue'],
        default='pick_red',
        help='Color handling: rgb=3ch; stdgreyconv=fixed 0.299/0.587/0.114; default = pick_red -- just run on first channel.'
    )
    return parser

### ------------------------ command-line tool ------------------------------- 
def cli(args: argparse.Namespace):
    # normalize paths
    args.output_dir  = Path(args.output_dir).expanduser().resolve()
    args.model_dir   = Path(args.model_dir).expanduser().resolve()
    args.original_dir = Path(args.original_dir).expanduser().resolve()
    
    # require original_dir to exists
    assert args.original_dir.exists(), f"[ERROR] {args.original_dir} does not exist."
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    ## what are the splits for the data 
    partition = ["train", "test", "validation"]
    dest_dir = create_micro_sam_dir(original_dir = args.original_dir,
                                   dest_dir_name = args.dest_dir_name,
                                   partition = partition,
                                   final_ph =  args.patch_shape, 
                                   rgb_to_grey=args.rgb_to_grey)
    remove_empty_instance_labels(dest_dir / "train" / "seg_mask", dest_dir / "train" / "image")
    remove_empty_instance_labels(dest_dir / "test" / "seg_mask",  dest_dir / "test"  / "image")
    remove_empty_instance_labels(dest_dir / "validation" / "seg_mask", dest_dir / "validation" / "image")
                               
    ### ------------------------ loader variables ---------------------------------- 
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training
    # The name of the checkpoint. The checkpoints will be stored in './checkpoints/<checkpoint_name>'
    mdy = strftime("%m%d%Y", gmtime()) 
    checkpoint_name = f"{args.dest_dir_name}_{args.model_type}_{mdy}"
    
    def load_pairs(img_dir: Path, seg_dir: Path):
        X, Y = [], []
        # Using a set for faster lookup if checking file existence
        stems = sorted(p.stem for p in img_dir.glob("*.png"))
        
        for stem in stems:
            path_x = img_dir / f"{stem}.png"
            path_y = seg_dir / f"{stem}_seg.tif"
            
            if not path_y.exists():
                print(f"Warning: Segmentation missing for {stem}")
                continue
    
            # Peek at the label to filter empties
            y = imageio.imread(path_y)
            if y.max() == 0:
                continue
                
            # Store paths as strings (common for many ML frameworks)
            X.append(str(path_x))
            Y.append(str(path_y))
            
        return X, Y
      
    train_X, train_Y = load_pairs(dest_dir/"train"/"image", dest_dir/"train"/"seg_mask")
    test_X,  test_Y  = load_pairs(dest_dir/"test"/"image",  dest_dir/"test"/"seg_mask")

    train_loader = sam_training.default_sam_loader(
        raw_paths= train_X,
        raw_key=None,
        label_paths= train_Y,
        label_key=None,
        with_segmentation_decoder=args.train_instance_segmentation,
        patch_shape=(args.patch_shape, args.patch_shape),
        batch_size=args.batch_size,
        is_seg_dataset=True,
        rois=None,
        shuffle=True,
        raw_transform=sam_training.identity,
        sampler=MinInstanceSampler(min_num_instances=1),
        max_sampling_attempts=500,   # or 1000
        min_size=4,   ## valid

    )
    
    test_loader = sam_training.default_sam_loader(
        raw_paths= test_X,
        raw_key=None,
        label_paths= test_Y,
        label_key=None,
        with_segmentation_decoder=args.train_instance_segmentation,
        patch_shape=(args.patch_shape, args.patch_shape),
        batch_size=args.batch_size,
        is_seg_dataset=True,
        rois=None,
        shuffle=True,
        raw_transform=sam_training.identity,
        sampler=MinInstanceSampler(min_num_instances=1),
        max_sampling_attempts=500,   # or 1000
        min_size=4,   ## valid

    )
    
    if args.print_imgs:
        check_loader(train_loader, 4, plt=True)
        # Save the current matplotlib figure
        plt.savefig(os.path.join(args.output_dir, "train_loader.png"), dpi=300, bbox_inches='tight')
        plt.close()
        check_loader(test_loader, 4, plt=True)
        plt.savefig(os.path.join(args.output_dir, "test_loader.png"), dpi=300, bbox_inches='tight')
        plt.close()
    
    microsam_epoch_loop(model_dir = args.model_dir,
                        output_dir = args.output_dir,
                        train_loader = train_loader,
                        test_loader = test_loader,
                        test_dir = str(dest_dir / "test"),
                        val_dir = str(dest_dir / "validation"),
                        checkpoint_name = checkpoint_name,
                        model_type =  args.model_type,
                        n_objects_per_batch = args.n_objects_per_batch,
                        max_epochs = args.max_epochs,
                        epoch_interval = args.epoch_interval,
                        f_one_nonimprove = args.f_one_nonimprove,
                        train_instance_segmentation = args.train_instance_segmentation,
                        tolerance = float(0.01))
                        
    return 0 ## ensures ran               

  
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

### supports both main function and and python - .py running 
if __name__ == "__main__":
    raise SystemExit(main())
  
