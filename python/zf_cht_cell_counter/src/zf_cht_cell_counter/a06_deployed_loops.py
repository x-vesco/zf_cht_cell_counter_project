import os
import getpass
from datetime import datetime
from math import sqrt
import json
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import polars as pl
import pandas as pd
from tqdm import tqdm
from PIL import Image
import torchvision.transforms.functional as TF  # for rgb_to_grayscale
import torch.nn.functional as F
from typing import Optional, Union, Literal

  ## my modules:
from .a02_dataset_transformations import TailDataset, InferenceDataset
from . import a04_utils as utils
from . import a05_model_architecture as model_arch
from .a09_lossopt_utils import resolve_loss_var_conflict, custom_criterion_loader, AdamS

  ## function for dice coefficent 
def dice_coefficient(prediction, target, epsilon=1e-07):
    prediction_copy = prediction.clone()
    prediction_copy[prediction_copy < 0] = 0
    prediction_copy[prediction_copy > 0] = 1
    intersection = abs(torch.sum(prediction_copy * target))
    union = abs(torch.sum(prediction_copy) + torch.sum(target))
    dice = (2. * intersection + epsilon) / (union + epsilon)
    return dice

    ## function for CHT class chosen_weight
def calc_chosen_weight(loader, squareroot: bool=True, device="cuda") -> torch.Tensor:
    pos = 0
    neg = 0
    for batch in loader:
        # unpack like your loop
        img, mask, image_path, padding, hw_og_dim, cht_binary, wgt_map = batch
        m = (mask > 0).to(torch.long)  # [B,1,H,W] or [B,H,W]
        if m.ndim == 4 and m.shape[1] == 1:
            m = m[:, 0]
        batch_pos = int(m.sum().item())
        batch_total = int(m.numel())
        batch_neg = batch_total - batch_pos
        pos += batch_pos
        neg += batch_neg
    
    if pos <= 0:
        pos_weight = 1.0  # fallback: no reweighting
        flag = "No positive pixels found; using pos_weight=1.0"
    else:
        ratio = neg / (pos + 1e-12)
        pos_weight = sqrt(ratio) if squareroot else ratio
        flag = "Using sqrt(Nneg/Npos)" if squareroot else "Using (Nneg/Npos)"

    chosen_weight = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    print(f"{flag} {pos_weight} pix weight")
    return chosen_weight

##---------------------TRAIN UNET FUNCTION START -------------------------------
def train_unet(root_dir,
               model_path,
               output_path,
               aug_type,
               rgb_to_grey='rgb', 
               mask_type: str = "tail",
               train_aug_multiply = 5, 
               batch_size = 16,
               learning_rate = 3e-4,
               epochs = 20,
               fract_cell_threshold = 0.7,
               needs_interpol = True,
               loss_function: str = "weighted_bce", 
               loss_cht_only: bool = True,
               loss_weightmap_use: bool = True, 
               weighted_BCEWithLogitsLoss: bool = False,
               optimizer: str = "AdamW",
               starting_model = None,
               number_non_improve = 10, 
               implementation = "Unet",
               nd2_chan: Optional[Literal["R", "G", "B", "GREY"]] = None,
               nd2_rgb_index: Optional[str] = "GR",
               post_proc_rescale: Optional[int] = None, 
):

    """
    Function to load in datasets created by Torchvision transformations,
    Run UNET model until a given number of Epochs and output metrics

    input:
    root_dir(str): file locations for images -- should have train + test folders inside
    model_path (str): directory for state directory of UNet models
    output_path (str): directory for metrics' csvs
    aug_type (str): type of augmentation approach in Class of create_dataset_transformations.py
    rgb_to_grey (str): fixed grayscale weighting (e.g., 0.299 R + 0.587 G + 0.114 B)
      "learn_grey" = 1x1 convolution network trained for greyscale conversion
      "stdgreyconv" = fixed grayscale weighting (e.g., 0.299 R + 0.587 G + 0.114 B)
      "rgb" = keep rgb 3 channels
    train_aug_multiply(int): # of augmentations per given training image
    batch_size = # of training samples in one pass to update weights
    learning_rate = step size of moving towards loss function -- default taken from Carvana ex.
    epochs (int): # of epochs or training iterations
    fract_cell_threshold (float): Fraction of cell in mask threshold for counting cell as detected in CHT
    mask_type(str) : either "tail" or "hspc" -- different ground truths depending on model
    weighted_BCEWithLogitsLoss(bol): True for calculated greater weight for positive class due to imbalence
    starting_model(str): path to a previous model to start at those given weights 
    post_proc_rescale(int): desired image dimension to rescale before model.eval
        - allows for running larger/smaller patches while rescaling to original model's dim
      
    output:
    saved_model(.pth): state dictionary of Pytorch model at diff checkpoints
    df_metrics(df, polar): polar df saved as csv that has loss, dcs for train test at each epoch
    *** also outputs two plots 1. dice over epcohs, 2. loss over epochs
    """
    ## loading in pandas for csv of hspcs counts
    hspcs_count_df = pl.read_csv('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_counted_images/combined_all_treatment_counts_cleaned_hspcs.csv')
    
    # getting date to save in output names 
    date_mm_dd_yyyy = datetime.now().strftime("%m%d%Y")
    
    ## counter for no improvement
    n_stagnent = 0
    ## for best checkpoint
    comp_score = 0
    best_global_t = 0
    
    poss_thresh = np.arange(0.20, 0.85, 0.05).tolist()
    if mask_type == "hspc":
        best_thresh_per_epoch = []
        best_f1_per_epoch = []
  
    
    # creating name, and filepaths for .pth(actual model), .csv(model metrics)
    root_base = os.path.basename(root_dir)
    if root_base == "crop_and_rotated" or root_base == "validation" or root_base == "stitched" or root_base == "patches":
        root_base = f"{root_base}_{os.path.basename(os.path.dirname(root_dir))}"
      
    save_name = (f"{implementation}_{mask_type}_{rgb_to_grey}_{aug_type}_{learning_rate}_{root_base}_loss_{loss_function}_chtonly{loss_cht_only}_{loss_weightmap_use}_{date_mm_dd_yyyy}")
    save_pth = (f"{save_name}_ckpt.pth")
    best_save_pth = f"best_{save_name}_ckpt.pth"
    metric_csv = (f"{save_name}_met.csv")
    ap_metrics_csv = (f"{save_name}_ap_metrics.csv")
    hspcs_csv = (f"{save_name}_hspcs_dice.csv")
    
    print(f"aug_type = {aug_type}")
    if mask_type == "tail":
        mask_suffix = "_mask.png"
    elif mask_type == "hspc":
        mask_suffix = "_seg.npy"
    else:
        raise NameError(f'mask_type variable must either be "tail" or "hspc" but is {mask_type}')

    print(f"Training for mask type {mask_type} which has suffix {mask_suffix}")
    ## need to save this path during loop
    best_model_path = os.path.join(output_path, best_save_pth)

    # init dataset for training
    train_dataset = TailDataset(
        root_path=root_dir,
        aug_type=aug_type,
        dataset_type="train",
        mask_type = mask_type,
        train_transform=True,  # Use training transformations
        train_aug_multiply=train_aug_multiply,   # Multiply dataset size with augmentations
        rgb_to_grey=rgb_to_grey,
        nd2_chan=nd2_chan,
        nd2_rgb_index=nd2_rgb_index
        )

    # init dataset for testing
    test_dataset = TailDataset(
        root_path=root_dir,
        aug_type=aug_type,
        dataset_type="test",
        mask_type = mask_type,
        train_transform=False, # No augmentations for test set
        rgb_to_grey=rgb_to_grey,
        nd2_chan=nd2_chan,
        nd2_rgb_index=nd2_rgb_index
    )

    # Create DataLoaders for data loading -- using 8 workers 
    train_loader = DataLoader(train_dataset, 
                              batch_size=batch_size, 
                              shuffle=True, 
                              num_workers=8,
                              persistent_workers=True)
    test_loader = DataLoader(test_dataset,
                             batch_size=batch_size, 
                             shuffle=False, 
                             num_workers=8,
                             persistent_workers=True)
    stat_loader = DataLoader(
                            train_dataset,
                            batch_size=1,      
                            shuffle=False,
                            num_workers=0,   
                            pin_memory=False)

                             
    # device should be cuda 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loss_resolve_output = resolve_loss_var_conflict(mask_type=mask_type,
                                                    loss_function=loss_function, 
                                                    loss_cht_only=loss_cht_only,
                                                    loss_weightmap_use=loss_weightmap_use,
                                                    weighted_BCEWithLogitsLoss=weighted_BCEWithLogitsLoss
                                  )
    loss_function, loss_cht_only, loss_weightmap_use = loss_resolve_output
    
    criterion = custom_criterion_loader(
                    mask_type=mask_type,
                    loss_function=loss_function,
                    loss_cht_only=loss_cht_only,
                    loss_weightmap_use=loss_weightmap_use,
                    loader=test_loader,
                    calc_chosen_weight=calc_chosen_weight
                    )

    ## saving training image dimensions for model reloading
    dims = []
    for k in range(min(10, len(train_dataset))):
        imgk, *_ = train_dataset[k]
        dims.append((int(imgk.shape[-2]), int(imgk.shape[-1])))

    if mask_type == "hspc":
        med_cell_area, ninety_five_perc_area = utils.calc_med_cell_p95_from_loader(stat_loader)
        
    # ensure all same + square
    hws = set(dims)
    if len(hws) != 1:
        raise ValueError(f"Inconsistent train dims found in dataset: {sorted(hws)}")
    H, W = next(iter(hws))
    if H != W:
        raise ValueError(f"Train images must be square, got H={H}, W={W}")
    train_dim = int(H)
    
    # using Adam optomizer 
    if implementation == "small_UNet":
        model = model_arch.small_UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "attention":
        model = model_arch.Attention_Unet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "r2unet":
        model = model_arch.R2U_Net(in_channels=3, out_channels=1, t=2, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "resnet18_resunet":
        model = model_arch.ResUNet(in_channels=3, out_channels=1, backbone="resnet18", rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "resnet50_resunet":
        model = model_arch.ResUNet(in_channels=3, out_channels=1, backbone="resnet50", rgb_to_grey=rgb_to_grey).to(device)
    else:    
        model = model_arch.UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    
    ## loads in previous model if is not None 
    if starting_model is not None:
        model.load_state_dict(torch.load(starting_model))
        print(f"Loading model {starting_model}")
    
    if optimizer == "AdamW":
        optimizer = AdamW(model.parameters(), lr=learning_rate)
        optimizer_name = "AdamW"
    elif optimizer == "AdamS":
        optimizer = AdamS(model.parameters(), lr=learning_rate)
        optimizer_name = "AdamS"
    else:
        raise ValueError('optimizer = {optimizer} currently supported optomizers are AdamS, AdamW')

    # emptying cache 
    torch.cuda.empty_cache()

    train_losses = []
    train_dcs = []
    train_cell_percs = []
    test_losses = []
    test_dcs = []
    test_cell_percs = []
    hspcs_counts_df_list = []
    ap_dfs = []
    epochs_list = []

    for epoch in tqdm(range(epochs)):
        model.train()
        train_running_loss = 0
        train_running_dc = 0
        train_running_cell_perc = 0
        epochs_list.append(epoch+1)
        if mask_type == "tail":
            ## for batch-sized weighed averages of dice scores
            dice_sum = {t: 0.0 for t in poss_thresh}
            dice_n = {t: 0 for t in poss_thresh}
        elif mask_type == "hspc":
            epoch_counts = {t: {"tp": 0, "fp": 0, "fn": 0} for t in poss_thresh}

        for idx, (img, mask, image_path, padding, hw_og_dim, cht_binary, wgt_map) in enumerate(tqdm(train_loader, position=0, leave=True)):
            img = img.float().to(device)
            
            if mask_type == "hspc":
                mask_int = mask
                mask = mask.to(torch.float32)
                mask = (mask > 0).float().to(device) 
            elif mask_type == "tail":
                mask = mask.float().to(device)
            else:
                print(f"Mask type: {mask_type} must be hspc or tail")

            B, C, H_before, W_before = img.shape ## getting old dimensions
            assert H_before == W_before, f"H:{H_before}W:{W_before} tail rescaled images must be equal"
      
            if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                assert isinstance(post_proc_rescale, int)

                img_in = F.interpolate(
                    img,
                    size=(post_proc_rescale, post_proc_rescale),    # (H_model, W_model)
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                img_in = img
        
            y_pred_small = model(img_in)  ## run model on "small"
            
            if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                ## bilinear bc logits probs
                y_pred = F.interpolate(
                    y_pred_small,
                    size=(H_before, W_before),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                y_pred = y_pred_small
                
            if mask_type == "hspc":
                cht_binary = cht_binary.float().to(device)
                wgt_map = wgt_map.float().to(device)
            
                loss = criterion(
                    y_pred,
                    mask,
                    weightmap=wgt_map,
                    cht_mask=cht_binary,
                )
            else:
                loss = criterion(y_pred, mask)

            dc = dice_coefficient(y_pred, mask)

            if mask_type == "hspc":
                ap_metrics_df, _, _ = utils.compare_instance_seg(y_pred=y_pred, 
                                      img=img, 
                                      mask=mask_int, 
                                      image_path=image_path, 
                                      cht_binary=cht_binary, 
                                      thresholds = [0.25, 0.50, 0.75], 
                                      epoch=epoch,
                                      train_test = "train",
                                      cellprob_thresholds = [0.5], 
                                      med_cell_area=med_cell_area, 
                                      ninety_five_perc_area=ninety_five_perc_area,
                                      save_prob_maps = False,
                                      rgb_to_grey = rgb_to_grey,
                                      save_fps_dir = None)
                ap_dfs.append(ap_metrics_df)
                
             # 'padding' is now a list of 4 Tensors or a Tensor of shape [4, batch_size].
            pad = padding
            if torch.is_tensor(pad):
                # accept [B,4] or [4,B]
                if pad.shape[0] == 4:
                    lefts, tops, rights, bottoms = pad[0], pad[1], pad[2], pad[3]
                else:
                    lefts, tops, rights, bottoms = pad[:,0], pad[:,1], pad[:,2], pad[:,3]
            else:
                lefts, tops, rights, bottoms = pad  # list/tuple of 4 tensors

            train_all_cell_perc = []
  
            for i in range(img.shape[0]):  # i in [0..batch_size-1]
    
                # computing single image dice -- connecting to csv of counts
                single_dice = dice_coefficient(y_pred[i], mask[i])
                single_dice = single_dice.detach().cpu().item()
                single_image_path = os.path.basename(image_path[i])
                # check if the current image exists in the DataFrame's "real_path" column
                df_check = hspcs_count_df.with_columns(
                    pl.col("real_path").is_in([single_image_path]).alias("contains")
                )
                
                if df_check.select(pl.col("contains").any()).item():
                  hspcs_row = hspcs_count_df.filter(pl.col("real_path") == single_image_path)
                  hspcs_comb = hspcs_row.with_columns([
                        pl.lit(single_dice).alias("single_dice"),
                        pl.lit(epoch).alias("epoch"),
                        pl.lit(idx).alias("batch_idx"),
                        pl.lit(i).alias("term_idx"),
                        pl.lit("train").alias("train_test_type")
                  ])
                  hspcs_counts_df_list.append(hspcs_comb)

                single_left = int(lefts[i].item())
                single_top = int(tops[i].item())
                single_right = int(rights[i].item())
                single_bottom = int(bottoms[i].item())
        
                #  have one sample's in the form of integers:
                single_padding = (single_left, single_top, single_right, single_bottom)
                
                # print(f"image_path::: {image_path[i]}")
                # print(f"single_padding::: {single_padding}")
                
                if needs_interpol:
                  # pass  to 'utils.compute_detected_cell_percentage'
                    cell_perc = utils.compute_detected_cell_percentage(mask=y_pred[i],
                                                                 image_path=image_path[i],
                                                                 padding=single_padding,
                                                                 fract_cell_threshold=0.7)
                    if cell_perc is None:
                        continue ## skip is None
                    train_all_cell_perc.append(cell_perc)
              
            if needs_interpol:
                train_avg_cell_perc = sum(train_all_cell_perc) / len(train_all_cell_perc) if train_all_cell_perc else 0                      
                train_running_cell_perc += train_avg_cell_perc
                train_cell_perc = train_running_cell_perc / (idx + 1)
                
            train_running_loss += loss.item()
            train_running_dc += dc.item()
            
            optimizer.zero_grad(set_to_none=True)    
            loss.backward()
            optimizer.step()
  
        train_loss = train_running_loss / (idx + 1)
        train_dc = train_running_dc / (idx + 1)
        
        if needs_interpol:
            train_cell_percs.append(train_cell_perc)
    
        train_losses.append(train_loss)
        train_dcs.append(train_dc)
  
        model.eval()
        test_running_loss = 0
        test_running_dc = 0
        test_running_cell_perc = 0
        
        with torch.no_grad():
            for idx, (img, mask, image_path, padding, hw_og_dim, cht_binary, wgt_map) in enumerate(tqdm(test_loader, position=0, leave=True)):
                img = img.float().to(device)
                
                if mask_type == "hspc":
                    mask_int = mask
                    mask = mask.to(torch.float32)
                    mask = (mask > 0).float().to(device) 
                elif mask_type == "tail":
                    mask = mask.float().to(device)
                else:
                    print(f"Mask type: {mask_type} must be hspc or tail")
    
                B, C, H_before, W_before = img.shape ## getting old dimensions
                assert H_before == W_before, f"H:{H_before}W:{W_before} tail rescaled images must be equal"
          
                if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                    assert isinstance(post_proc_rescale, int)

                    img_in = F.interpolate(
                        img,
                        size=(post_proc_rescale, post_proc_rescale),    # (H_model, W_model)
                        mode="bilinear",
                        align_corners=False,
                    )
                else:
                    img_in = img
            
                y_pred_small = model(img_in)  ## run model on "small"
                
                if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                    ## bilinear bc logits probs
                    y_pred = F.interpolate(
                        y_pred_small,
                        size=(H_before, W_before),
                        mode="bilinear",
                        align_corners=False,
                    )
                else:
                    y_pred = y_pred_small
                    
                if mask_type == "hspc":
                    cht_binary = cht_binary.float().to(device)
                    wgt_map = wgt_map.float().to(device)
                    loss = criterion(y_pred, mask, weightmap=wgt_map, cht_mask=cht_binary)
                else:
                    loss = criterion(y_pred, mask)
            
                dc = dice_coefficient(y_pred, mask)
                
                if mask_type == "tail":
                    print(f"\n[Batch {idx}] Average Dice by threshold:")
                    dice_by_thresh = utils.dice_by_threshold(y_pred, mask, poss_thresh)
                    for t, score in dice_by_thresh.items(): ## multiply by batch size
                        dice_sum[t] += score * mask.shape[0]
                        dice_n[t]   += mask.shape[0]
                        
                if mask_type == "hspc":
                    ap_metrics_df, _, _ = utils.compare_instance_seg(y_pred=y_pred, 
                                          img=img, 
                                          mask=mask_int, 
                                          image_path=image_path, 
                                          cht_binary=cht_binary, 
                                          thresholds = [0.25, 0.50, 0.75], 
                                          epoch=epoch,
                                          train_test = "test", 
                                          cellprob_thresholds = poss_thresh,
                                          med_cell_area=med_cell_area, 
                                          ninety_five_perc_area=ninety_five_perc_area, 
                                          rgb_to_grey = rgb_to_grey,
                                          save_prob_maps = False,
                                          save_fps_dir = None)
                    ap_dfs.append(ap_metrics_df)

                      ## for finding best F1
                    for t in poss_thresh:
                        rows = ap_metrics_df.loc[
                            (ap_metrics_df["cellprob_threshold"] == t) &
                            (np.isclose(ap_metrics_df["threshold"], 0.5)) &
                            (ap_metrics_df["inst_seg_type"] == "fps"),
                            :
                        ]
                        # be robust to column name casing
                        tp_col = "tp" if "tp" in rows.columns else ("tp" if "tp" in rows.columns else None)
                        fp_col = "fp" if "fp" in rows.columns else ("fp" if "fp" in rows.columns else None)
                        fn_col = "fn" if "fn" in rows.columns else ("fn" if "fn" in rows.columns else None)
                        assert tp_col and fp_col and fn_col, "ONE OF THE TP FP FN ARE MESSED UP"
                        epoch_counts[t]["tp"] += int(rows[tp_col].sum())
                        epoch_counts[t]["fp"] += int(rows[fp_col].sum())
                        epoch_counts[t]["fn"] += int(rows[fn_col].sum())

                # 'padding' is now a list of 4 Tensors or a Tensor of shape [4, batch_size].
                lefts = padding[0]
                tops = padding[1]
                rights = padding[2]
                bottoms = padding[3]
                
                test_all_cell_perc = []
                for i in range(img.shape[0]):  # i in [0..batch_size-1]
                  
                    # computing single image dice -- connecting to csv of counts
                    single_dice = dice_coefficient(y_pred[i], mask[i])
                    single_dice = single_dice.detach().cpu().item()
                    single_image_path = os.path.basename(image_path[i])
                    # check if the current image exists in the DataFrame's "real_path" column
                    df_check = hspcs_count_df.with_columns(
                        pl.col("real_path").is_in([single_image_path]).alias("contains")
                    )
                    
                    if df_check.select(pl.col("contains").any()).item():
                      hspcs_row = hspcs_count_df.filter(pl.col("real_path") == single_image_path)
                      hspcs_comb = hspcs_row.with_columns([
                            pl.lit(single_dice).alias("single_dice"),
                            pl.lit(epoch).alias("epoch"),
                            pl.lit(idx).alias("batch_idx"),
                            pl.lit(i).alias("term_idx"),
                            pl.lit("test").alias("train_test_type")
                      ])
                      hspcs_counts_df_list.append(hspcs_comb)
                    # else:
  
                    single_left = int(lefts[i].item())
                    single_top = int(tops[i].item())
                    single_right = int(rights[i].item())
                    single_bottom = int(bottoms[i].item())
            
                    #  have one sample's in the form of integers:
                    single_padding = (single_left, single_top, single_right, single_bottom)
                    
  
                    if needs_interpol:
                      # pass  to 'utils.compute_detected_cell_percentage'
                        cell_perc = utils.compute_detected_cell_percentage(mask=y_pred[i],
                                                                     image_path=image_path[i],
                                                                     padding=single_padding,
                                                                     fract_cell_threshold=0.7)
                        if cell_perc is None:
                            continue ## skip
                        test_all_cell_perc.append(cell_perc)  
                
                if needs_interpol:
                    test_avg_cell_perc = sum(test_all_cell_perc) / len(test_all_cell_perc) if test_all_cell_perc else 0                      
                    test_running_cell_perc += test_avg_cell_perc
                        
                test_running_loss += loss.item()
                test_running_dc += dc.item()
                
            test_loss = test_running_loss / (idx + 1)
            test_dc = test_running_dc / (idx + 1)
            
            if needs_interpol:
                test_cell_perc = test_running_cell_perc / (idx + 1)
  
        test_losses.append(test_loss)
        test_dcs.append(test_dc)
        if needs_interpol:
            test_cell_percs.append(test_cell_perc)
        
        print("-" * 30)
        print(f"Training Loss EPOCH {epoch + 1}: {train_loss:.4f}")
        print(f"Training DICE EPOCH {epoch + 1}: {train_dc:.4f}")
        if aug_type == "original" and needs_interpol == True:
          print(f"Training Cell %epochs Cover {epoch + 1}: {train_cell_perc:.4f}")
        print("\n")
        print(f"Validation Loss EPOCH {epoch + 1}: {test_loss:.4f}")
        print(f"Validation DICE EPOCH {epoch + 1}: {test_dc:.4f}")
        if needs_interpol:
          print(f"Validation Cell % Cover {epoch + 1}: {test_cell_perc:.4f}")
          print("-" * 30)
        
        ##  FINDING THE BEST CHPT
        if mask_type == "tail":    
            avg_dice = {t: (dice_sum[t] / dice_n[t]) if dice_n[t] else float("nan")
                        for t in poss_thresh}
            best_t, best_score = max(avg_dice.items(), key=lambda x: x[1])
            score_name = "DICE"
        elif mask_type == "hspc":
            avg_f1 = {}
            for t, c in epoch_counts.items():
                denom = 2 * c["tp"] + c["fp"] + c["fn"]
                avg_f1[t] = 0.0 if denom == 0 else (2.0 * c["tp"]) / denom
            best_t, best_score = max(avg_f1.items(), key=lambda kv: kv[1])
            score_name = "F1 at 0.5"
        print(f"Best threshold: {best_t:.2f}  ({score_name} = {best_score:.4f})")

        ## NEEDS TO BE LAST -- IF NOT WILL BREAK PREMATRUALY 
        ## counts the number of times -- has not improved
        if epoch == 0:
            min_test_loss = min(test_losses) # making sure doesnt take current one
        else:
            min_test_loss = min(test_losses[:-1]) # making sure doesnt take current one
  
        if best_score > comp_score:
            torch.save(model.state_dict(), best_model_path)
            comp_score = best_score
            best_global_t = best_t

        if test_loss < min_test_loss:
            n_stagnent = 0
        else:
            n_stagnent += 1
        if n_stagnent >= number_non_improve:
            print(f"Epoch {epoch + 1} complete. Best loss: {min_test_loss:.4f}")
            break ## stop the training

    # creating polar structure 
    df_loss_dc_export = pl.DataFrame({
        "epochs_list": epochs_list,
        "train_loss": train_losses,
        "test_loss": test_losses,
        "train_dc": train_dcs,
        "test_dc": test_dcs
    })
  
  
    if train_cell_percs:  # only add these columns if they exist
      df_loss_dc_export = df_loss_dc_export.with_columns(
          pl.Series("train_cell_perc", train_cell_percs)
      )
    
    if test_cell_percs:  # only add these columns if they exist
      df_loss_dc_export = df_loss_dc_export.with_columns(
          pl.Series("test_cell_perc", test_cell_percs)
      )
  
    ## unique_model_path
    model_path = os.path.join(output_path,save_pth)

    ## Saving the model
    torch.save(model.state_dict(), model_path)
    
    ## unique output path for csv 
    metric_output_path = os.path.join(output_path,metric_csv)
    hspcs_count_output_path = os.path.join(output_path,hspcs_csv)
    ap_metrics_output_path = os.path.join(output_path,ap_metrics_csv)
  
    # save the polars df as a csv
    df_loss_dc_export.write_csv(metric_output_path)
    print(f"Sucessful Loss/DICE csv {os.path.exists(metric_output_path)}")

    
    ## concentrate and then save hspcs count as csv
    # first, determine a standard schema based on the first DataFrame
    if hspcs_counts_df_list:
        schema = hspcs_counts_df_list[0].schema
        
        # all df to same schema
        hspcs_counts_df_list = [
            i.cast(schema) for i in hspcs_counts_df_list
        ]
    
        # Now concatenate
        hspcs_counts_df = pl.concat(hspcs_counts_df_list, how="vertical")
        hspcs_counts_df.write_csv(hspcs_count_output_path)
    else:
        print("hspcs_counts_df_list is empty. No export of hspcs counts.")
    
    ## save ap_dfs panda to csv
    if mask_type == 'hspc': 
        metric_ap_df = pd.concat(ap_dfs)
        metric_ap_df.to_csv(ap_metrics_output_path, index=False)
        print(f"Sucessful Metric AP csv {os.path.exists(ap_metrics_output_path)}")
    
    if nd2_chan is not None:
        train_imgs =  sorted({f for f in os.listdir(os.path.join(root_dir, "train")) if f.lower().endswith(".nd2")})
        test_imgs =  sorted({f for f in os.listdir(os.path.join(root_dir, "test")) if f.lower().endswith(".nd2")})
    else:
        train_imgs =  sorted({f for f in os.listdir(os.path.join(root_dir, "train")) if f.lower().endswith(".png") and not (f.lower().endswith("_mask.png") or f.lower().endswith("_full.png") or f.lower().endswith("_cellseg.png"))})
        test_imgs = sorted({f for f in os.listdir(os.path.join(root_dir, "test")) if f.lower().endswith(".png") and not (f.lower().endswith("_mask.png") or f.lower().endswith("_full.png") or f.lower().endswith("_cellseg.png"))})

    
    save_dict = {
        # run info
        "date":  date_mm_dd_yyyy, 
        "time": datetime.now().strftime("%H:%M:%S"),
        "mach_date_time": datetime.now().isoformat(timespec="seconds"),
        "user": getpass.getuser(),
    
        # dataset info
        "dataset_source": str(root_dir),
        "train_size": len(train_dataset) / train_aug_multiply,
        "test_size": len(test_dataset),
        "mask_suffix": mask_suffix,
        "train_imgs": train_imgs, 
        "test_imgs": test_imgs,
        "train_dim": int(train_dim),
        
        # model info
        "starting_model": str(starting_model) if starting_model else None,
        "pos_weight": float(chosen_weight.item()) if weighted_BCEWithLogitsLoss and mask_type == "tail" else None,
    
        # training params
        "aug_type": aug_type,
        "rgb_to_grey": rgb_to_grey,
        "train_aug_multiply": train_aug_multiply,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "epochs_completed": len(train_losses),
        "fract_cell_threshold": fract_cell_threshold,
        "needs_interpol": needs_interpol,
        "mask_type": mask_type,
        "weighted_BCEWithLogitsLoss": weighted_BCEWithLogitsLoss,
        "loss_function": loss_function,
        "loss_cht_only": loss_cht_only,
        "loss_weightmap_use": loss_weightmap_use,
        "optimizer": optimizer_name,
        "number_non_improve": number_non_improve,
    
        # results
        "final_train_loss": train_losses[-1],
        "final_test_loss": test_losses[-1],
        "final_train_dice": train_dcs[-1],
        "final_test_dice": test_dcs[-1],
        "best_test_loss": min(test_losses),
        "best_score": comp_score,
        "best_threshold": best_global_t,
        "final_train_cell_perc": train_cell_percs[-1] if train_cell_percs else None,
        "final_test_cell_perc": test_cell_percs[-1] if test_cell_percs else None,
    
        # output paths
        "model_path": model_path,
        "best_model_path": best_model_path,
        "metric_csv": metric_output_path,
        "hspcs_count_csv": hspcs_count_output_path,
        "ap_metrics_csv": ap_metrics_output_path
    }
    if  mask_type == "hspc":
        save_dict.update({
             "med_cell_area": float(med_cell_area),
             "ninety_five_perc_area": float(ninety_five_perc_area) 
             })
             
    if os.path.exists(best_model_path):
        save_path = best_model_path
    elif os.path.exists(model_path):
        save_path = model_path
    else:
        raise ValueError("Cannot find a saved model -- please check memory")
    
    json_path = save_path.removesuffix("_ckpt.pth") + ".json"
    with open(json_path, "w") as f:
        json.dump(save_dict, f, indent=2)
    print(f"Metadata saved to {json_path}")
        
    return save_path
      

##---------------------TRAIN UNET FUNCTION END --------------------------------

##---------------------TEST UNET FUNCTION START -------------------------------
def test_unet(model_path,
              root_dir,  
              output_path,
              aug_type,
              rgb_to_grey='rgb', 
              batch_size = 16,
              med_cell_area: float = 8.9980950365118, 
              ninety_five_perc_area: float = 14.0, 
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "tail",
              loss_function: str = "weighted_bce", 
              loss_cht_only: bool = True,
              loss_weightmap_use: bool = True, 
              weighted_BCEWithLogitsLoss: bool = False,
              implementation = "Unet", 
              save_prob_maps = False, 
              cellprob_thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
              validation = False,
              nd2_chan: Optional[Literal["R", "G", "B", "GREY"]] = None,
              nd2_rgb_index: Optional[str] = "GB",
              post_proc_rescale: Optional[int] = None
              ):
    """
    Function to load in datasets created by Torchvision transformations,
    And test already trained UNET model and print out metrics

    input:
    model_dir (str): directory for state directory of UNet models
    model_name (str): name of model in directory 
    root_dir (str): file locations for images -- should have train + test folders inside
    output_path (str): path for csv of metrics on test images
    batch_size (int): number of images/masks per batch
    fract_cell_threshold (float): Percentage of cell in mask threshold for counting cell as detected in CHT
    mask_type(str) : either "tail" or "hspc" -- different ground truths depending on model
    weighted_BCEWithLogitsLoss(bol): True for calculated greater weight for positive class due to imbalence
    save_prob_maps (bol): save the probability maps -- esp when computing for full image
    output:
    given_metrics(df, polar): polar df saved as csv that has loss, dcs for test with given params etc
    """
    ## loading in pandas for csv of hspcs counts
    hspcs_count_df = pl.read_csv('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_counted_images/combined_all_treatment_counts_cleaned_hspcs.csv')
    hspcs_counts_df_list = []
    model_path = str(model_path)
    root_dir = str(root_dir)
    output_path = str(output_path)
    ## i.e. save_name = (f"rgb_{aug_type}_{date_mm_dd_yyyy}")
    if not os.path.exists(model_path):
        model_path = os.path.expanduser(model_path)
    if not os.path.exists(root_dir):
        root_dir = os.path.expanduser(root_dir)
    if not os.path.exists(output_path):
        if output_path.startswith("~/"):
            output_path = os.path.expanduser(output_path)
        if not os.path.exists(output_path):
            output_path = os.makedirs(output_path)
    
    ## getting the model name
    model_name = os.path.basename(model_path)    
  
    ## saving date of testing
    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
    
    ## root name 
    root_samples_name = os.path.basename(root_dir)

    if mask_type == "tail":
        mask_suffix = "_mask.png"
    elif mask_type == "hspc":
        mask_suffix = "_seg.npy"
    else:
        raise NameError(f'mask_type variable must either be "tail" or "hspc" but is {mask_type}')

    
    # expanding output path
    csv_save_name = (f"{root_samples_name}_{rgb_to_grey}_{aug_type}_tested_{date_mm_dd_yyyy}.csv")
    metric_save_name = (f"{root_samples_name}_{rgb_to_grey}_{aug_type}_tested_{date_mm_dd_yyyy}_ap_metrics.csv")
    spec_output_csv = os.path.join(output_path,csv_save_name)
    metric_output_csv = os.path.join(output_path,metric_save_name)
    
    if validation:
        dataset_type = "validation"
    else:    
        dataset_type = "test"
    
    # Create the test dataset / loader
    test_dataset = TailDataset(
        root_path=root_dir,
        aug_type=aug_type,
        dataset_type=dataset_type,  
        mask_type = mask_type, # specifically for test data
        train_transform=False,  # no augmentations for test
        rgb_to_grey=rgb_to_grey,
        nd2_chan=nd2_chan,
        nd2_rgb_index=nd2_rgb_index
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False)
        
    model_dir = os.path.dirname(model_path)
    if not os.path.exists(model_dir):
        model_dir = os.path.expanduser(model_dir)

    # device should be cuda 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loss_resolve_output = resolve_loss_var_conflict(mask_type=mask_type,
                                                    loss_function=loss_function, 
                                                    loss_cht_only=loss_cht_only,
                                                    loss_weightmap_use=loss_weightmap_use,
                                                    weighted_BCEWithLogitsLoss=weighted_BCEWithLogitsLoss
                                  )
    loss_function, loss_cht_only, loss_weightmap_use = loss_resolve_output

    criterion = custom_criterion_loader(
                    mask_type=mask_type,
                    loss_function=loss_function,
                    loss_cht_only=loss_cht_only,
                    loss_weightmap_use=loss_weightmap_use,
                    loader=test_loader,
                    calc_chosen_weight=calc_chosen_weight
                    )

    # using Adam optomizer 
    if implementation == "small_UNet":
        model = model_arch.small_UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "attention":
        model = model_arch.Attention_Unet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "r2unet":
        model = model_arch.R2U_Net(in_channels=3, out_channels=1, t=2, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "resnet18_resunet":
        model = model_arch.ResUNet(in_channels=3, out_channels=1, backbone="resnet18", rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "resnet50_resunet":
        model = model_arch.ResUNet(in_channels=3, out_channels=1, backbone="resnet50", rgb_to_grey=rgb_to_grey).to(device)
    else:    
        model = model_arch.UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)

    ## loading in state dict -- this rn will be epoch 20
    model.load_state_dict(torch.load(model_path))
    
    ap_dfs = []
    ## for counting hspcs
    epoch_counts = None
    if mask_type == "hspc":
        epoch_counts = {t: {"tp": 0, "fp": 0, "fn": 0} for t in cellprob_thresholds}

    model.eval()
    
    ## for batch-sized weighed averages of dice scores
    dice_sum = {t: 0.0 for t in cellprob_thresholds}
    dice_n = {t: 0   for t in cellprob_thresholds}
    test_running_loss = 0
    test_running_dc = 0
    test_running_cell_perc = 0
    with torch.no_grad():
        for idx, (img, mask, image_path, padding, hw_og_dim, cht_binary, wgt_map) in enumerate(tqdm(test_loader, position=0, leave=True)):
            img = img.float().to(device)
            
            if mask_type == "hspc":
                mask_int = mask
                mask = mask.to(torch.float32)
                mask = (mask > 0).float().to(device) 
                y_pred = model(img)
                
            elif mask_type == "tail":
                mask = mask.float().to(device)

                B, C, H_before, W_before = img.shape ## getting old dimensions
                assert H_before == W_before, f"H:{H_before}W:{W_before} tail rescaled images must be equal"
          
                if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                    assert isinstance(post_proc_rescale, int)
                    og_size = (post_proc_rescale, post_proc_rescale)
            
                    img_in = F.interpolate(
                        img,
                        size=og_size,    # (H_model, W_model)
                        mode="bilinear",
                        align_corners=False,
                    )
                else:
                    img_in = img
            
                y_pred_small = model(img_in)  ## run model on "small"
                
                if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                    ## bilinear bc logits probs
                    y_pred = F.interpolate(
                        y_pred_small,
                        size=(H_before, W_before),
                        mode="bilinear",
                        align_corners=False,
                    )
                else:
                    y_pred = y_pred_small
            else:
                print(f"Mask type: {mask_type} must be hspc or tail")
        
            if mask_type == "hspc":
                cht_binary = cht_binary.float().to(device)
                wgt_map = wgt_map.float().to(device)
            
                loss = criterion(
                    y_pred,
                    mask,
                    weightmap=wgt_map,
                    cht_mask=cht_binary,
                )
            else:
                loss = criterion(y_pred, mask)
        
            dc = dice_coefficient(y_pred, mask)
            
            if mask_type == "tail":
                print(f"\n[Batch {idx}] Average Dice by threshold:")
                dice_by_thresh = utils.dice_by_threshold(y_pred, mask, cellprob_thresholds)
                for t, score in dice_by_thresh.items(): ## multiply by batch size
                    dice_sum[t] += score * mask.shape[0]
                    dice_n[t]   += mask.shape[0]
                    
            if mask_type == "hspc":
                ap_metrics_df, _, _ = utils.compare_instance_seg(y_pred=y_pred, 
                                      img=img, 
                                      mask=mask_int, 
                                      image_path=image_path, 
                                      cht_binary=cht_binary, 
                                      thresholds = [0.25, 0.50, 0.75], 
                                      epoch=0,
                                      train_test = "test", 
                                      cellprob_thresholds = cellprob_thresholds,
                                      med_cell_area=med_cell_area, 
                                      ninety_five_perc_area=ninety_five_perc_area, 
                                      rgb_to_grey = rgb_to_grey,
                                      save_prob_maps = True,
                                      save_fps_dir = None)

                ap_dfs.append(ap_metrics_df)
                
                for t in cellprob_thresholds:
                    rows = ap_metrics_df.loc[
                        (ap_metrics_df["cellprob_threshold"] == t) &
                        (np.isclose(ap_metrics_df["threshold"], 0.5)) &
                        (ap_metrics_df["inst_seg_type"] == "fps"),
                        :
                    ]
                    tp_col = "tp"
                    fp_col = "fp"
                    fn_col = "fn"
            
                    epoch_counts[t]["tp"] += int(rows[tp_col].sum())
                    epoch_counts[t]["fp"] += int(rows[fp_col].sum())
                    epoch_counts[t]["fn"] += int(rows[fn_col].sum())

    
            # 'padding' is now a list of 4 Tensors or a Tensor of shape [4, batch_size].
            lefts = padding[0]
            tops = padding[1]
            rights = padding[2]
            bottoms = padding[3]
            
            test_all_cell_perc = []
            for i in range(img.shape[0]):  # i in [0..batch_size-1]
              
                # computing single image dice -- connecting to csv of counts
                single_dice = dice_coefficient(y_pred[i], mask[i])
                single_dice = single_dice.detach().cpu().item()
                single_image_path = os.path.basename(image_path[i])
                # check if the current image exists in the DataFrame's "real_path" column
                df_check = hspcs_count_df.with_columns(
                    pl.col("real_path").is_in([single_image_path]).alias("contains")
                )
                
                if df_check.select(pl.col("contains").any()).item():
                  hspcs_row = hspcs_count_df.filter(pl.col("real_path") == single_image_path)
                  hspcs_comb = hspcs_row.with_columns([
                        pl.lit(single_dice).alias("single_dice"),
                        pl.lit(idx).alias("batch_idx"),
                        pl.lit(i).alias("term_idx"),
                        pl.lit("test").alias("train_test_type")
                  ])
                  hspcs_counts_df_list.append(hspcs_comb)
                  # else:
    
                single_left = int(lefts[i].item())
                single_top = int(tops[i].item())
                single_right = int(rights[i].item())
                single_bottom = int(bottoms[i].item())
        
                #  have one sample's in the form of integers:
                single_padding = (single_left, single_top, single_right, single_bottom)
                
    
                if needs_interpol:
                  # pass  to 'utils.compute_detected_cell_percentage'
                    cell_perc = utils.compute_detected_cell_percentage(mask=y_pred[i],
                                                                 image_path=image_path[i],
                                                                 padding=single_padding,
                                                                 fract_cell_threshold=0.7)
                    if cell_perc is None:
                        continue ## skip
                    test_all_cell_perc.append(cell_perc)  
            
            if needs_interpol:
                test_avg_cell_perc = sum(test_all_cell_perc) / len(test_all_cell_perc) if test_all_cell_perc else 0                      
                test_running_cell_perc += test_avg_cell_perc
                    
            test_running_loss += loss.item()
            test_running_dc += dc.item()
            
        test_loss = test_running_loss / (idx + 1)
        test_dc = test_running_dc / (idx + 1)
        
        if needs_interpol:
            test_cell_perc = test_running_cell_perc / (idx + 1)


    print("-" * 30)
    print(f"test loss: {test_loss:.4f}")
    print(f"test DICE: {test_dc:.4f}")
    # print(f"test % Cover: {test_cell_perc:.4f}")
    print("-" * 30)

    if mask_type == "tail":    
        avg_dice = {t: (dice_sum[t] / dice_n[t]) if dice_n[t] else float("nan")
                    for t in cellprob_thresholds}
        print("\nAverage Dice Scores by Threshold:")
        print("-" * 35)
        print(f"{'Threshold':<12}{'Dice Score':>12}")
        print("-" * 35)
        for t in sorted(avg_dice):
            print(f"{t:<12.2f}{avg_dice[t]:>12.4f}")
        print("-" * 35)
      
        best_t, best_score = max(avg_dice.items(), key=lambda x: x[1])
        print(f"Best threshold: {best_t:.2f}  (Dice = {best_score:.4f})")
    elif mask_type == "hspc":
        avg_f1 = {}
        for t, c in epoch_counts.items():
            denom = 2 * c["tp"] + c["fp"] + c["fn"]
            avg_f1[t] = 0.0 if denom == 0 else (2.0 * c["tp"]) / denom
    
        best_t, best_score = max(avg_f1.items(), key=lambda kv: kv[1])
        print("\nAverage F1 Scores by Threshold:")
        print("-" * 35)
        print(f"{'Threshold':<12}{'F1 Score':>12}")
        print("-" * 35)
        for t in sorted(avg_f1):
            print(f"{t:<12.2f}{avg_f1[t]:>12.4f}")
        print("-" * 35)
        print(f"Best threshold: {best_t:.2f}  (F1 = {best_score:.4f})")
    
    scores = {} ## named field to merge with dict
    if mask_type == "tail":
        scores.update({"best_threshold": best_t, "best_score": best_score})
    elif mask_type == "hspc":
        scores.update({"best_threshold": best_t, "best_score": best_score})

        # creating polar structure 
    test_export_df = pl.DataFrame({
        "img_source": root_dir,
        "aug_type": aug_type,
        "rgb_to_grey": rgb_to_grey,
        "model_path": model_path, 
        "test_loss": test_loss,
        "test_dc": test_dc,
        **scores
    })
    # save the polars df as a csv
    test_export_df.write_csv(spec_output_csv)
    
    ## save ap_dfs panda to csv
    if mask_type == "hspc": 
        metric_ap_df = pd.concat(ap_dfs)
        metric_ap_df.to_csv(metric_output_csv, index=False)
        
    return float(best_t)    

##---------------------=TEST UNET FUNCTION START -------------------------------
def run_unet(model_path,
             root_dir,  
             output_path,
             aug_type,
             batch_size = 16,
             med_cell_area: float = 8.9980950365118, 
             ninety_five_perc_area: float = 14.0,
             fract_cell_threshold = 0.7,
             mask_type = "hspc",
             implementation = "Unet", 
             save_prob_maps = True,
             cellprob_threshold = 0.5,
             post_proc_rescale: Optional[int] = None, 
             nd2_chan: Optional[Literal["R", "G", "B", "GREY"]] = None,
             nd2_rgb_index: Optional[str] = "GB",
             rgb_to_grey: str = "rgb",
             ):
    """
    Function to load in datasets created by Torchvision transformations,
    And test already trained UNET model and print out metrics

    input:
    model_dir (str): directory for state directory of UNet models
    model_name (str): name of model in directory 
    root_dir (str): file locations for images -- should have train + test folders inside
    output_path (str): path for csv of metrics on test images
    batch_size (int): number of images/masks per batch
    fract_cell_threshold (float): Percentage of cell in mask threshold for counting cell as detected in CHT
    mask_type(str) : either "tail" or "hspc" -- here this refers to the "goals" of running UNET
      -- the "hspcs" refers to running a HSPC model on CHT patches to create probs.npy maps
      -- the "tail" refers to running a CHT "tail" model on full images to create CHT images (_mask.png)
    weighted_BCEWithLogitsLoss(bol): True for calculated greater weight for positive class due to imbalence
    save_prob_maps (bol): save the probability maps -- esp when computing for full image
    output:
    given_metrics(df, polar): polar df saved as csv that has loss, dcs for test with given params etc
    """

    ## i.e. save_name = (f"rgb_{aug_type}_{date_mm_dd_yyyy}")
    model_path = str(model_path) 
    root_dir = str(root_dir)    
    output_path = str(output_path)    

    if not os.path.exists(model_path):
        model_path = os.path.expanduser(model_path)
    if not os.path.exists(root_dir):
        root_dir = os.path.expanduser(root_dir)
    if not os.path.exists(output_path):
        if output_path.startswith("~/"):
            output_path = os.path.expanduser(output_path)
        if not os.path.exists(output_path):
            output_path = os.makedirs(output_path)

    ## saving date of testing
    date_mm_dd_yyyy = datetime.now().strftime("%m_%d_%Y")
    
    ## root name and expanding output path
    root_samples_name = os.path.basename(root_dir)
    metric_save_name = (f"{root_samples_name}_{rgb_to_grey}_cellcounts_{date_mm_dd_yyyy}_ap_metrics.csv")
    metric_output_csv = os.path.join(root_dir,metric_save_name)

    inf_dataset = InferenceDataset(image_dir=root_dir, 
                                  aug_type = aug_type, 
                                  cutoff_small = None, 
                                  cutoff_large = None,
                                  nd2_chan = nd2_chan,
                                  nd2_rgb_index = nd2_rgb_index, 
                                  rgb_to_grey = rgb_to_grey)
                                  
    inf_loader = DataLoader(inf_dataset, batch_size=batch_size, shuffle=False)

    # device should be cuda 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # using Adam optomizer 
    if implementation == "small_UNet":
        model = model_arch.small_UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "attention":
        model = model_arch.Attention_Unet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "r2unet":
        model = model_arch.R2U_Net(in_channels=3, out_channels=1, t=2, rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "resnet18_resunet":
        model = model_arch.ResUNet(in_channels=3, out_channels=1, backbone="resnet18", rgb_to_grey=rgb_to_grey).to(device)
    elif implementation == "resnet50_resunet":
        model = model_arch.ResUNet(in_channels=3, out_channels=1, backbone="resnet50", rgb_to_grey=rgb_to_grey).to(device)
    else:    
        model = model_arch.UNet(in_channels=3, num_classes=1, rgb_to_grey=rgb_to_grey).to(device)

    ## loading in state dict
    model.load_state_dict(torch.load(model_path))
    
    if mask_type == "hspc":
        ap_dfs = []
        for idx, (img, path, padding, hw_og_dim) in enumerate(tqdm(inf_loader, position=0, leave=True)):

            img = img.float().to(device) ## (B, C, H_orig, W_orig)
            B, C, H_before, W_before = img.shape ## getting old dimensions
            assert H_before == W_before, f"H:{H_before}W:{W_before} tail rescaled images must be equal"
            
            if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                assert isinstance(post_proc_rescale, int)
                og_size = (post_proc_rescale, post_proc_rescale)
        
                img_in = F.interpolate(
                    img,
                    size=og_size,    # (H_model, W_model)
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                img_in = img
        
            y_pred_small = model(img_in)  ## run model on "adjusted" images
            
            if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                ## bilinear bc logits probs
                y_pred = F.interpolate(
                    y_pred_small,
                    size=(H_before, W_before),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                y_pred = y_pred_small

            ap_metrics_df, _, _ = utils.compare_instance_seg(y_pred=y_pred, 
                                  img=img, 
                                  mask=None, 
                                  image_path=path, 
                                  cht_binary=None, 
                                  thresholds = [0.25, 0.50, 0.75], 
                                  epoch=0,
                                  train_test = "test", 
                                  cellprob_thresholds = [0.5],
                                  med_cell_area=med_cell_area, 
                                  ninety_five_perc_area=ninety_five_perc_area, 
                                  save_prob_maps = save_prob_maps,
                                  rgb_to_grey = rgb_to_grey,
                                  save_fps_dir = None)
            ap_dfs.append(ap_metrics_df)   
        metrics_df = pd.concat(ap_dfs)    
        metrics_df.to_csv(metric_output_csv, index=False)
        
    elif mask_type == "tail":
        for idx, (img, paths, padding, hw_og_dim) in enumerate(tqdm(inf_loader, position=0, leave=True)):
          
            img = img.float().to(device) ## (B, C, H_orig, W_orig)
            
            B, C, H_before, W_before = img.shape ## getting old dimensions
            assert H_before == W_before, f"H:{H_before}W:{W_before} tail rescaled images must be equal"
            
            if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                assert isinstance(post_proc_rescale, int)
                og_size = (post_proc_rescale, post_proc_rescale)
        
                img_in = F.interpolate(
                    img,
                    size=og_size,    # (H_model, W_model)
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                img_in = img
        
            y_pred_small = model(img_in)  ## run model on "small"
            
            if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                ## bilinear bc logits probs
                y_pred = F.interpolate(
                    y_pred_small,
                    size=(H_before, W_before),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                y_pred = y_pred_small

            utils.gen_original_dimension_mask_batchwise(y_pred = y_pred, 
                                                        paths = paths, 
                                                        padding = padding, 
                                                        hw_og_dim = hw_og_dim, 
                                                        cellprob_threshold=cellprob_threshold)
    else:
        raise ValueError("mask_type needs to be hspc or tail: {mask_type}")
      
def run_split_cht_unet(root_dir,
                      small_model_path,
                      large_model_path,
                      cutoff,
                      small_model_rgb_to_grey,
                      large_model_rgb_to_grey,
                      small_model_aug_type,
                      large_model_aug_type,
                      batch_size = 16,
                      small_implementation = "Unet", 
                      large_implementation = "Unet",
                      small_cellprob_threshold = 0.5,
                      large_cellprob_threshold = 0.5,
                      split_small_dir = None, 
                      split_large_dir = None,
                      between_model_path = None, 
                      between_model_rgb_to_grey = None,
                      between_model_aug_type = None,
                      split_between_dir = None,
                      between_implementation = None,
                      between_cellprob_threshold = None,
                      small_post_proc_rescale: Optional[int] = None, 
                      between_post_proc_rescale: Optional[int] = None, 
                      large_post_proc_rescale: Optional[int] = None):
    """
    Running multiple CHT models for many splits
    input:
    root_dir (str): file locations for images 
    model_path (str):
        small* - model for imgs cht prediction below and at cutoff
        large* - model for imgs above cutoff 
    cutoff (int): the max image dimension used to dilleniate model choise
    batch_size (int): number of images in which inference is ran at once
    implementation (str):  archetecture used (Unet, Attention_Unet, R2U_Net, small_Unet)
        small*
        large*
    cellprob_threshold (flt): (small, large)
      - probability cut-off for choise as class = 1, CHT
    split_small_dir + large_small_dir (str): directory names where images will be saved if 
    want to seperate small and large images based on cutoff in daughter directories 
      - directory/split__dir/new_images+masks
    returns
    - _mask.png (IMG) of the same path ran on respective model based on max dim cutoff
    """
    if isinstance(cutoff, tuple) and len(cutoff) == 2:
        cutoff_small, cutoff_large = cutoff
    elif isinstance(cutoff, int):
        cutoff_small = cutoff
        cutoff_large = None
    small_model_path = str(small_model_path) 
    large_model_path = str(large_model_path)    
    root_dir = str(root_dir)    
    
    if not os.path.exists(small_model_path):
        small_model_path = os.path.expanduser(small_model_path)
    if not os.path.exists(large_model_path):
        large_model_path = os.path.expanduser(large_model_path)
    if not os.path.exists(root_dir):
        root_dir = os.path.expanduser(root_dir)
    
    if split_small_dir is not None:
        os.makedirs(os.path.join(root_dir, split_small_dir), exist_ok = True)
    if split_large_dir is not None:
        os.makedirs(os.path.join(root_dir, split_large_dir), exist_ok = True)
    if split_between_dir is not None and between_model_path is not None:
        between_model_path = str(between_model_path)
        os.makedirs(os.path.join(root_dir, split_between_dir), exist_ok = True)

    ## class function to run so we have each model seperately 
    class ModelRunner:
        def __init__(self, model_path, implementation, rgb_to_grey, post_proc_rescale=None, device="cuda"):
            self.device = device if torch.cuda.is_available() else "cpu"
            self.implementation = implementation
            self.rgb_to_grey = rgb_to_grey
            self.post_proc_rescale = post_proc_rescale
    
            # build + load once
            self.model = self._build_model().to(self.device)
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
    
        def _build_model(self):
            if self.implementation == "attention":
                return model_arch.Attention_Unet(3, 1, rgb_to_grey=self.rgb_to_grey)
            elif self.implementation == "r2unet":
                return model_arch.R2U_Net(3, 1, t=2, rgb_to_grey=self.rgb_to_grey)
            elif self.implementation == "small_UNet":
                return model_arch.small_UNet(3, 1, rgb_to_grey=self.rgb_to_grey)
            else:
                return model_arch.UNet(3, 1, rgb_to_grey=self.rgb_to_grey)
    
        def __call__(self, img_tensor: torch.Tensor) -> torch.Tensor:
            img_tensor = img_tensor.to(self.device)
            B, C, H_before, W_before = img_tensor.shape
            assert H_before == W_before, f"Expected square input, got H={H_before}, W={W_before}"
    
            if self.post_proc_rescale is not None and int(self.post_proc_rescale) != int(H_before):
                target = (int(self.post_proc_rescale), int(self.post_proc_rescale))
                img_in = F.interpolate(img_tensor, size=target, mode="bilinear", align_corners=False)
            else:
                img_in = img_tensor
    
            with torch.no_grad():
                y_small = self.model(img_in)
    
            if self.post_proc_rescale is not None and int(self.post_proc_rescale) != int(H_before):
                y = F.interpolate(y_small, size=(H_before, W_before), mode="bilinear", align_corners=False)
            else:
                y = y_small
    
            return y

    small_dataset = InferenceDataset(image_dir=root_dir,
                                         aug_type = small_model_aug_type, 
                                         cutoff_small = cutoff_small,
                                         cutoff_large = cutoff_large,
                                         direction = "below",
                                         rgb_to_grey = small_model_rgb_to_grey)
    large_dataset = InferenceDataset(image_dir=root_dir,
                                         aug_type = large_model_aug_type, 
                                         cutoff_small = cutoff_small,
                                         cutoff_large = cutoff_large,
                                         direction = "above",
                                         rgb_to_grey = large_model_rgb_to_grey)
    if cutoff_large is not None:
        assert between_model_rgb_to_grey is not None, "Between rgb_to_grey {between_model_rgb_to_grey} needs to be defined"
        between_dataset = InferenceDataset(    image_dir=root_dir, 
                                               aug_type = between_model_aug_type,
                                               cutoff_small = cutoff_small,
                                               cutoff_large = cutoff_large,
                                               direction = "between",
                                               rgb_to_grey = between_model_rgb_to_grey)
                                         
    # device hould be cuda 
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if len(small_dataset) > 0:
        small_loader = DataLoader(small_dataset,
                                  batch_size=batch_size,
                                  shuffle=False)
        small_runner = ModelRunner(model_path = small_model_path, 
                                  implementation = small_implementation, 
                                  rgb_to_grey = small_model_rgb_to_grey, 
                                  post_proc_rescale = small_post_proc_rescale,
                                  device=device)
          ## small model interference
        for img, path, padding, hw_og_dim in small_loader:
            y_pred = small_runner(img.float())
            utils.gen_original_dimension_mask_batchwise(
                y_pred=y_pred, 
                paths=path, 
                padding=padding, 
                hw_og_dim=hw_og_dim, 
                cellprob_threshold=small_cellprob_threshold, 
                down_path = split_small_dir)
                
    if len(large_dataset) > 0:
        large_loader = DataLoader(large_dataset,
                                  batch_size=batch_size,
                                  shuffle=False)
                                        
        large_runner = ModelRunner(model_path = large_model_path, 
                                                implementation = large_implementation, 
                                                rgb_to_grey = large_model_rgb_to_grey, 
                                                post_proc_rescale = large_post_proc_rescale,
                                                device=device)
          ## large model inference
        for img, path, padding, hw_og_dim in large_loader:
            y_pred = large_runner(img.float())
            utils.gen_original_dimension_mask_batchwise(
                y_pred=y_pred, 
                paths=path, 
                padding=padding, 
                hw_og_dim=hw_og_dim, 
                cellprob_threshold=large_cellprob_threshold, 
                down_path = split_large_dir)
    if cutoff_large is not None and len(between_dataset) > 0:       
        between_loader = DataLoader(between_dataset,
                                    batch_size=batch_size,
                                    shuffle=False)
                                    
        assert between_implementation is not None, "Between implementation {between_implementation} needs to be defined"
        assert between_model_path is not None, "Between model path {between_model_path} needs to be defined"

        between_runner = ModelRunner(model_path = between_model_path, 
                                                  implementation = between_implementation, 
                                                  rgb_to_grey = between_model_rgb_to_grey, 
                                                  post_proc_rescale = between_post_proc_rescale,
                                                  device=device)
          ## large model inference
        for img, path, padding, hw_og_dim in between_loader:
            y_pred = between_runner(img.float())
            utils.gen_original_dimension_mask_batchwise(
                y_pred=y_pred, 
                paths=path, 
                padding=padding, 
                hw_og_dim=hw_og_dim, 
                cellprob_threshold=large_cellprob_threshold, 
                down_path = split_between_dir)
