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

import foundational_model_utils as found_utils ## from same directory

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'zf_cht_cell_counter/src'))
sys.path.insert(0, src_path)
from zf_cht_cell_counter import a04_utils as utils

## ALL OF THE VARIABLES THAT NEED TO BE DECLARED -----------------------------          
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
        
        img_stems = {p.stem for p in img_files if not p.stem.endswith("_mask") and not p.stem.endswith("_seg")}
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
                    cht_png = Image.fromarray(cht_mask)
                    cht_png.save(new_cht_path)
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
                      thresholds: Optional[Iterable[float]] = None):  
      
    dir_path = Path(dir_path).expanduser().resolve()
    assert dir_path.exists(), f"Directory: {dir_path} does not exist "
    if thresholds is None:
        thresholds = [0.5] # default
    else:
        thresholds = [float(t) for t in thresholds]

    imgs, seg_masks, cht_masks, img_paths, preds = [], [], [], [], []
    best_chpt = str(model_dir / checkpoint_name / "best.pt")
    assert best_ckpt.exists(), f"Cannot find finetuned checkpoint: {best_ckpt}"

    dir_path = Path(dir_path).expanduser().resolve()
    img_dir = dir_path / "image"
    seg_dir = dir_path / "seg_mask"
    cht_dir = dir_path / "cht_mask"
    stems = [str(p.stem for p in img_dir.rglob("*.png")]
    for stem in stems:
        img_path = img_dir / f"{stem}.png"
        seg_path = seg_dir / f"{stem}_mask.png"
        cht_path = cht_dir / f"{stem}_seg.npy"
        if img_path.exists() and seg_path.exists() and cht_path.exists():
            img = io.imread(img_path)
            seg = io.imread(seg_path).astype(np.int32, copy=False) # label image
            cht = (io.imread(cht_path) > 0).astype(np.uint8) # binary 0/1
            H, W = img.shape[:2]
            assert seg.shape[:2] == (H, W) and cht.shape[:2] == (H, W), \
            f"{stem}: dims mismatch img{img.shape} seg{seg.shape} cht{cht.shape}"
            pred = run_automatic_instance_segmentation(
                image=img,
                checkpoint_path=str(best_chpt),
                model_type=model_type,
                device=device,
            )
            preds.append(pred.astype(np.int32, copy=False))
            imgs.append(img) 
            seg_masks.append(seg) 
            cht_masks.append(cht) 
            img_paths.append(str(img_path))
            
    n = len(imgs)
    assert n > 0, f"No samples found in {dir_path}"
    assert n == len(seg_masks) == len(cht_masks) == len(preds) == len(img_paths), \
        f"len mismatch: imgs {len(imgs)} segs {len(seg_masks)} chts {len(cht_masks)} preds {len(preds)} paths {len(img_paths)}"
    ## comparing instance segmentation at I.O.U >= 0.5
    inst_df, mean, ninety =  utils.compare_instance_seg(y_pred = pred, 
                                                       img = imgs, 
                                                       mask = seg_masks, 
                                                       image_path = img_paths, 
                                                       cht_binary = cht_masks, 
                                                       thresholds = thresholds, 
                                                       epoch = epoch, 
                                                       train_test = "test",
                                                       cellprob_thresholds = None,
                                                       med_cell_area = 9, 
                                                       ninety_five_perc_area = 14, 
                                                       save_prob_maps = False,
                                                       save_fps_dir = None)
    return inst_df
## -----------------------------------------------------------------------------
##---------------------------micro-sam epoch loop ------------------------------
def microsam_epoch_loop(model_dir: str,
                        output_dir: str,
                        train_loader,
                        test_loader,
                        test_dir: Optional[str] = None,
                        val_dir: Optional[str] = None,
                        checkpoint_name: str = "",
                        model_type: str = "stardist_vers_fluo_finetune",
                        n_objects_per_batch: int = 5,
                        max_epochs: int = 800,
                        epoch_interval: int = 10,
                        f_one_nonimprove: int = 50,
                        tolerance: float = 0.01):
    '''
    args:
      starting_model_name (str): name of stardist starting model (default: 2D_versatile_fluo)
      local_name (str): model name in chosen model_dir
      model_dir (str): chosen directory to save stardist model
      output_dir (str): output directory to save model's instance seg analysis 
      max_epochs (int): highest number of allowed epochs
      epoch_interval (int): # of epochs between instance segmentation testing
      f_one_nonimprove (int): # of epochs before stopping due to no improvement in F1 score
      tolerance (float): difference between previous F1 score to be considered improvement 
      augmenter: stardist augmenter function or None
      use_gpu (bol): var if gpu with gpu_tools available for training/inference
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
    test_path = output_dir / f"test_{local_name}_start_{starting_model_name}_{mdy}_ap_metrics.csv"
    val_path = output_dir / f"val_{local_name}_start_{starting_model_name}_{mdy}_ap_metrics.csv"
    max_f1 = float(0)
    ## number of intervals for stopping
    temperance = ceil(f_one_nonimprove / epoch_interval)
    non_improve = int(0) ## counter for non improvement at epoch intervals
    inst_dfs = [] ## collecting all interval instance seg 
        
    ## declaring device 
    device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training

    ## iterate through each needed epoch
    for ep in epochs:
        if ep == epoch_interval:
            chpt_pth = None
        else:
            chpt_pth = str(model_dir / checkpoint_name / "latest.pt")
  
        ## run training
        sam_training.train_sam(
            name=checkpoint_name,
            save_root=model_dir,
            model_type=model_type,
            train_loader=train_loader,
            test_loader=test_loader,
            n_epochs=epoch_interval,
            checkpoint_path = chpt_pth,
            n_objects_per_batch=n_objects_per_batch,
            with_segmentation_decoder=train_instance_segmentation,
            device=device
        )

        inst_df = inst_seg_dir_wise(dir_path = test_dir, 
                                    epoch = ep, 
                                    thresholds = [0.25, 0.50, 0.75])  

        inst_dfs.append(inst_df) ## add in stats from instance seg 
        tot_tp = inst_df["tp"].sum()
        tot_fp = inst_df["fp"].sum()
        tot_fn = inst_df["fn"].sum()
        tot_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0
        tot_recall = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0
        tot_f1 = (2*tot_prec*tot_recall) / (tot_prec+tot_recall) if  (tot_prec+tot_recall) > 0 else 0
        print(f"Epoch {ep}: Test Images - AP = {tot_prec:.3f}, Recall = {tot_recall:.3f}, F1 = {tot_f1:.3f}")
        if tot_f1 <= (max_f1+tolerance):
            non_improve += 1
            latest_weights = model.logdir / "weights_now.h5"
            best_weights = model.logdir / "weights_best_f1.h5"
            if latest_weights.exists():
                copy2(latest_weights, best_weights)
                print(f"Saved new best F1 checkpoint: {best_weights}")
            if non_improve >= temperance:
                test_df = pd.concat(inst_dfs, axis = 0)
                print(f"Early stopping at epoch {ep} (F1 = {tot_f1}) (no F1 improvement for {temperance} checks).")
                val_df = inst_seg_dir_wise(dir_path = test_dir, 
                                           epoch = ep, 
                                           thresholds = np.arange(0.2, 0.95, 0.05).tolist())  
                val_df.to_csv(val_path)
                test_df.to_csv(test_path)
        else:
            non_improve = 0
            max_f1 = tot_f1               
    ## if runs to max epoch        
    test_df = pd.concat(inst_dfs, axis = 0)
    print(f"Full training to epoch {ep} Test :(F1 = {tot_f1})")
    val_df = inst_seg_dir_wise(dir_path = test_dir, 
                               epoch = ep, 
                               thresholds = np.arange(0.2, 0.95, 0.05).tolist())  
    val_df.to_csv(val_path)
    test_df.to_csv(test_path)

## ----------------------------------------------------------------------------

  ## keyence directory
keyence_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations"
  ## chem screen directory
chemscreen_dir = "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root"
#   ## creating directories for each group
# training_groups = found_utils.create_crop_image_folders(smaller_dir = keyence_dir,
#                                                         larger_dir =  chemscreen_dir,
#                                                         desired_ph = patch_height,
#                                                         folder_name_prefix = "fitting",
#                                                         combined_name = "combined",
#                                                         perc_test = 0.1,
#                                                         perc_val = 0.1)
  ## b/c above operation has already been done once
training_groups = ["/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root",
"/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_tail_image_annotations",
"/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_chem_screen_temp_root"
]

if len(training_groups) == 2:
    small_dir, large_dir = training_groups
elif len(training_groups) == 3:
    combined_dir, small_dir, large_dir = training_groups
else:
    raise ValueError(f"length of output ({len(training_groups)}) of create_crop_image_folders must be 2 or 3")
### ------------------------ directory variables ------------------------------- 
## where output csv is saved
output_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam')
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
## where models with save
model_dir = "/workspace/ai_imaging_models/models/stardist"

dest_dir_name = "micro_sam_comb_training"
partition = ["train", "test", "validation"]
# create_micro_sam_dir(original_dir = os.path.join(combined_dir, "patches"),
#                     dest_dir_name = dest_dir_name,
#                     partition = partition,
#                     scale_factor =  int(4),
#                     as_gray = True)
### ------------------------ loader variables ---------------------------------- 
raw_key, label_key = "*.png", "*_seg.png"
batch_size = 1  # the training batch size
patch_shape = (512, 512)  # the size of patches for training
train_instance_segmentation = True
print_imgs = False
### declaring paths that are generated from create_micro_sam_dir
data_root = Path(combined_dir).parent / dest_dir_name
train_raw   = str(data_root / "train" / "image")  
train_label = str(data_root / "train" / "seg_mask")
test_raw    = str(data_root / "test"  / "image")
test_label  = str(data_root / "test"  / "seg_mask")
### ---------------------------------------------------------------------------- 
### ------------------------ training variables -------------------------------- 
n_objects_per_batch = 5  # the number of objects per batch that will be sampled
device = "cuda" if torch.cuda.is_available() else "cpu"  # the device/GPU used for training
n_epochs = 3  # how long we train (in epochs)
model_type = "vit_b_lm"
# The name of the checkpoint. The checkpoints will be stored in './checkpoints/<checkpoint_name>'
mdy = strftime("%m%d%Y", gmtime()) 
checkpoint_name = f"micro_sam_{model_type}_{mdy}"
### ---------------------------------------------------------------------------- 


train_loader = sam_training.default_sam_loader(
    raw_paths= train_raw,
    raw_key=raw_key,
    label_paths= train_label,
    label_key=label_key,
    with_segmentation_decoder=train_instance_segmentation,
    patch_shape=patch_shape,
    batch_size=batch_size,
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
    with_segmentation_decoder=train_instance_segmentation,
    patch_shape=patch_shape,
    batch_size=batch_size,
    is_seg_dataset=True,
    rois=None,
    shuffle=True,
    raw_transform=sam_training.identity,
    sampler=None,
)

if print_imgs:
    check_loader(train_loader, 4, plt=True)
    # Save the current matplotlib figure
    plt.savefig(os.path.join(optpth, "train_loader.png"), dpi=300, bbox_inches='tight')
    plt.close()
    check_loader(test_loader, 4, plt=True)
    plt.savefig(os.path.join(optpth, "test_loader.png"), dpi=300, bbox_inches='tight')
    plt.close()

# run training
sam_training.train_sam(
    name=checkpoint_name,
    save_root=model_dir,
    model_type=model_type,
    train_loader=train_loader,
    val_loader=test_loader,
    n_epochs=n_epochs,
    n_objects_per_batch=n_objects_per_batch,
    with_segmentation_decoder=train_instance_segmentation,
    device=device,
)
