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
import argparse

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils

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

def create_micro_sam_dir(
    original_dir: str,
    dest_dir_name: str = "micro_sam_comb_training",
    partition: list = ["train", "test", "validation"],
    scale_factor: int = 4,
    as_gray: bool = True):
    
    ## create directories
    source_dir = Path(original_dir).expanduser().resolve()
    dest_dir = Path( source_dir.parents[1] / dest_dir_name) ## placing at grandparent root
    for split in partition:
        (dest_dir / split / "image").mkdir(parents=True, exist_ok=True)
        (dest_dir / split / "seg_mask").mkdir(parents=True, exist_ok=True)
        (dest_dir / split / "cht_mask").mkdir(parents=True, exist_ok=True)

        search_dir = source_dir / split
        img_files = list(search_dir.rglob("*.png"))
        seg_files = list(search_dir.rglob("*_seg.npy"))
        
        print(f"{len(img_files)} .png files found")
        print(f"{len(seg_files)} _seg.npy files found")
        
        def base_from_mask(p: Path) -> str:
            # "foo_mask.png" -> "foo"
            return p.stem[:-5] if p.stem.endswith("_mask") else p.stem
        
        def base_from_seg(p: Path) -> str:
            # "foo_seg.npy" -> "foo"
            return p.stem[:-4] if p.stem.endswith("_seg") else p.stem
        
        img_stems = {p.stem for p in img_files if not p.stem.endswith("_mask") and not p.stem.endswith("_seg")  and not p.stem.endswith("_croprot")}
        mask_stems = {base_from_mask(p) for p in img_files if p.stem.endswith("_mask")}
        seg_stems  = {base_from_seg(p)  for p in seg_files}
        
        complete_stems = img_stems & mask_stems & seg_stems
        print(f"img:{len(img_stems)} mask:{len(mask_stems)} seg:{len(seg_stems)} complete:{len(complete_stems)}")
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
                        seg_nump, _, _ = relabel_sequential(seg_nump)
                        cht_mask = msk_up.squeeze(0).squeeze(0).numpy().round().astype(np.int32)  # H'xW'
                    else:
                        # just transpose to CHW now
                        img_tp = np.transpose(img, (2, 0, 1))  # CxHxW
                        seg_nump = sp
                        
                    if as_gray:
                        img_tp_rescale = found_utils.to_grayscale(img_tp)
                    else:    
                        ## converting to float32 per cellpose documentation 
                        img_tp_rescale = img_tp.astype(np.float32) / 255.0
                        
                    print(f"{Path(image).name}: max:{np.max(img_tp_rescale)} dtype: {img_tp_rescale.dtype}")
                    print(f"{Path(image).name}: max:{np.max(seg_nump)} dtype: {seg_nump.dtype}")
                    print(f"{Path(image).name}: max:{np.max(cht_mask)} dtype: {cht_mask.dtype}")
                    new_img_path = str(dest_dir / split / "image" /  f"{stem}.png")
                    new_seg_path = str(dest_dir / split / "seg_mask" / f"{stem}_seg.png")
                    new_cht_path = str(dest_dir / split / "cht_mask" / f"{stem}_mask.png")
                    img_png = Image.fromarray(img_tp_rescale)
                    img_png.save(new_img_path)
                    sp_png = Image.fromarray(seg_nump)
                    sp_png.save(new_seg_path)
                    cht_png = Image.fromarray(cht_mask.astype(np.uint8))
                    cht_png.save(new_cht_path)
    return dest_dir                    
## -----------------------from micro-sam notebook ------------------------------
def run_automatic_instance_segmentation(
    image: np.ndarray,
    checkpoint_path: Union[os.PathLike ,str],
    model_type: str = "vit_b_lm",
    device: Optional[Union[str, torch.device]] = None,
    tile_shape: Optional[Tuple[int, int]] = None,
    halo: Optional[Tuple[int, int]] = None,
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
    # Step 1: Get the 'predictor' and 'segmenter' to perform automatic instance segmentation.
    predictor, segmenter = get_predictor_and_segmenter(
        model_type=model_type,  # choice of the Segment Anything model
        checkpoint=checkpoint_path,  # overwrite to pass your own finetuned model.
        device=device,  # the device to run the model inference.
        is_tiled=(tile_shape is not None),  # whether to run automatic segmentation.
    )

    # Step 2: Get the instance segmentation for the given image.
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
                      checkpoint_path: str = "latest.pth",
                      model_type: str = "vit_b_lm",
                      device: str = "cuda",
                      thresholds: Optional[Iterable[float]] = None):  
      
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
        seg_path = seg_dir / f"{stem}_seg.png"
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
        seg = io.imread(seg_path).astype(np.int32, copy=False) # label image
        cht = (io.imread(cht_path) > 0).astype(np.uint8) # binary 0/1
        H, W = img.shape[:2]
        assert seg.shape[:2] == (H, W) and cht.shape[:2] == (H, W), \
        f"{stem}: dims mismatch img{img.shape} seg{seg.shape} cht{cht.shape}"
        pred = run_automatic_instance_segmentation(
            image=img,
            checkpoint_path=str(checkpoint_path),
            model_type=model_type,
            device=device,
        )
        preds.append(pred.astype(np.int32, copy=False))
        imgs.append(img) 
        seg_masks.append(seg) 
        cht_masks.append(cht) 
        img_paths.append(str(img_path))
            
    assert len(imgs) > 0, f"No samples found in {dir_path}"
    assert len(imgs) == len(seg_masks) == len(cht_masks) == len(preds) == len(img_paths), \
        f"len mismatch: imgs {len(imgs)} segs {len(seg_masks)} chts {len(cht_masks)} preds {len(preds)} paths {len(img_paths)}"
    ## comparing instance segmentation at I.O.U >= 0.5
    med_cell_area, ninety_five_perc_area = utils.calc_med_cell_p95(mask=seg_masks,
                                                                   med_cell_area=9,
                                                                   ninety_five_perc_area=14)
    inst_df, mean, ninety =  utils.compare_instance_seg(y_pred = preds, 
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
## delete later -- test to make sure inst_seg_dir_wise is functioning
# dest_dir = Path("~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/testing_micro_sam_comb/test").expanduser().resolve()
# inst_seg_dir_wise(dir_path = str(dest_dir),
#                   epoch =10, 
#                   checkpoint_path = "/workspace/ai_imaging_models/models/micro_sam/checkpoints/micro_sam_vit_\
# b_lm_09182025/latest.pt",
#                   device = "cuda",
#                   thresholds = [0.25, 0.50, 0.75])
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
    latest_weights = model_dir / "models"/ "checkpoints" / checkpoint_name / "latest.pt"
    best_weights = model_dir / "models"/ "checkpoints" / checkpoint_name / "best.pt"
        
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
        if tot_f1 > (max_f1+tolerance):
            non_improve = 0
            max_f1 = tot_f1 
            if latest_weights.exists():
                copy2(latest_weights, best_weights)
        else:  
            non_improve += 1
            if latest_weights.exists():
                copy2(latest_weights, best_weights)
                print(f"Saved new best F1 checkpoint: {best_weights}")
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
    parser.add_argument('--dest_dir_name', metavar='name_new_directory', type=str, default=(Path.cwd() / "microsam_imgs"),
                        help='''New directory where new images will be copied and follow format:
                                train/image/img_1.png
                                test/cht_mask/img_1_mask.png
                                validation/seg_mask/img_1_seg.npy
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
    parser.add_argument('--scale_factor', metavar='scale', type=int, default=4,
                        help='Scale factor: Size of image increase i.e. (128,128) x scale_factor(4) = (512,512)')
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
                        
    return parser

### ------------------------ command-line tool ------------------------------- 
def cli(args: argparse.Namespace):
    # normalize paths
    args.output_dir  = Path(args.output_dir).expanduser().resolve()
    args.model_dir   = Path(args.model_dir).expanduser().resolve()
    args.original_dir = Path(args.original_dir).expanduser().resolve()
    
    ## create tuple
    patch_shape= (args.patch_shape, args.patch_shape)

    
    # require original_dir to exists
    assert args.original_dir.exists(), f"[ERROR] {args.original_dir} does not exist."
    
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    ## what are the splits for the data 
    partition = ["train", "test", "validation"]
    dest_dir = create_micro_sam_dir(original_dir = args.original_dir,
                                   dest_dir_name = args.dest_dir_name,
                                   partition = partition,
                                   scale_factor =  args.scale_factor, 
                                   as_gray = True)
    ### ------------------------ loader variables ---------------------------------- 
    raw_key, label_key = "*.png", "*_seg.png"
    ### declaring paths that are generated from create_micro_sam_dir
    train_raw   = str(dest_dir / "train" / "image")  
    train_label = str(dest_dir / "train" / "seg_mask")
    test_raw    = str(dest_dir / "test"  / "image")
    test_label  = str(dest_dir / "test"  / "seg_mask")
    ### ------------------------ training variables -------------------------------- 
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training
    # The name of the checkpoint. The checkpoints will be stored in './checkpoints/<checkpoint_name>'
    mdy = strftime("%m%d%Y", gmtime()) 
    checkpoint_name = f"micro_sam_{args.model_type}_{mdy}"

    train_loader = sam_training.default_sam_loader(
        raw_paths= train_raw,
        raw_key=raw_key,
        label_paths= train_label,
        label_key=label_key,
        with_segmentation_decoder=args.train_instance_segmentation,
        patch_shape=patch_shape,
        batch_size=args.batch_size,
        is_seg_dataset=True,
        rois=None,
        shuffle=True,
        raw_transform=sam_training.identity,
        sampler=None,
    )
    
    test_loader = sam_training.default_sam_loader(
        raw_paths= test_raw,
        raw_key=raw_key,
        label_paths= test_label,
        label_key=label_key,
        with_segmentation_decoder=args.train_instance_segmentation,
        patch_shape=patch_shape,
        batch_size=args.batch_size,
        is_seg_dataset=True,
        rois=None,
        shuffle=True,
        raw_transform=sam_training.identity,
        sampler=None,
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
  
