import os
import getpass
from datetime import datetime
from math import sqrt
import time
import json
import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
import polars as pl
import pandas as pd
from tqdm import tqdm
import torch.nn.functional as F
from typing import Optional, Union, Literal

  ## my modules:
from zf_cht_cell_counter.preproc.datasets import TailDataset
import zf_cht_cell_counter.training.model_arch as model_arch
from zf_cht_cell_counter.training.optomizers import AdamS

from zf_cht_cell_counter.training.losses import (
  resolve_loss_var_conflict, 
  custom_criterion_loader
)

from zf_cht_cell_counter.eval.metrics import (
  dice_by_threshold, 
  compute_detected_cell_percentage,
  _dice_at_threshold,
)

from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95_from_loader

from zf_cht_cell_counter.utils.measure_compute import (
  TrainingMetricsTracker,
  count_trainable_parameters,
  directory_size_bytes,
)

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
        img, mask, image_path, padding, wh_og_dim, cht_binary, wgt_map = batch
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
    fract_cell_threshold (float): DEPRECIATED NOW IF CELL CENTER IN CONSIDERED POSITIVE: Fraction of cell in mask threshold for counting cell as detected in CHT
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
    preprocess_start = time.perf_counter()    
    # getting date to save in output names 
    mdy = datetime.now().strftime("%m%d%Y")
    
    ## counter for no improvement
    n_stagnent = 0
    ## for best checkpoint
    comp_score = 0
    best_global_t = 0.5
    
    poss_thresh = np.arange(0.20, 0.85, 0.05).tolist()
    if mask_type == "hspc":
        best_thresh_per_epoch = []
        best_f1_per_epoch = []
  
    
    # creating name, and filepaths for .pth(actual model), .csv(model metrics)
    root_base = os.path.basename(root_dir)
    if root_base == "crop_and_rotated" or root_base == "validation" or root_base == "stitched" or root_base == "patches":
        root_base = f"{root_base}_{os.path.basename(os.path.dirname(root_dir))}"
      
    # expanding output path
    run_id = f"{implementation}_{mask_type}_{rgb_to_grey}_{aug_type}_{mdy}"
    save_pth = f"{run_id}_ckpt.pth"
    best_save_pth = f"best_{run_id}_ckpt.pth"
    metric_csv = f"{run_id}_metrics.csv"
    ap_metrics_csv = f"{run_id}_ap_metrics.csv"
    per_img_save_name = f"{run_id}_per_img_best.csv"    
    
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
    
    ## DELETE LATER NEED THIS BUGGING
    debug_weightmap = os.getenv("ZF_DEBUG_WEIGHTMAP", "0").strip().lower() in {"1", "true", "yes", "y"}
    debug_weightmap_max = int(os.getenv("ZF_DEBUG_WEIGHTMAP_MAX", "8"))
    require_hspc_weightmap = os.getenv("ZF_REQUIRE_HSPC_WEIGHTMAP", "0").strip().lower() in {"1", "true", "yes", "y"}
    warned_uniform_weightmap = False
    
    criterion = custom_criterion_loader(
                    mask_type=mask_type,
                    loss_function=loss_function,
                    loss_cht_only=loss_cht_only,
                    loss_weightmap_use=loss_weightmap_use,
                    loader=test_loader,
                    calc_chosen_weight=calc_chosen_weight
                    )
    ## hard to get from criterion calculation                
    chosen_weight = None
    if weighted_BCEWithLogitsLoss and mask_type == "tail":
        chosen_weight = calc_chosen_weight(stat_loader, device=device)
                    

    ## saving training image dimensions for model reloading
    dims = []
    for k in range(min(10, len(train_dataset))):
        imgk, *_ = train_dataset[k]
        dims.append((int(imgk.shape[-2]), int(imgk.shape[-1])))

    if mask_type == "hspc":
        med_cell_area, ninety_five_perc_area = calc_med_cell_p95_from_loader(stat_loader)
        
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
    
    ## gpu/cpu tracking!
    preprocess_seconds = time.perf_counter() - preprocess_start
    tracker = TrainingMetricsTracker(
        output_dir=output_path,
        run_name=run_id,
        patch_size=f"{train_dim}x{train_dim}",
        upscale_factor=(float(post_proc_rescale) / float(train_dim)) if post_proc_rescale else 1.0,
    )    

    train_losses = []
    train_dcs = []
    test_losses = []
    test_dcs = []
    ap_dfs = []
    epochs_list = []

    ## default
    stop_reason = "max_epochs"
    for epoch in tqdm(range(epochs)):
        
        ## reset vars
        tracker.start_epoch(epoch + 1)      
        train_running_loss = 0.0
        train_running_dc = 0.0
        n_cell_batches = 0      
        
        model.train()
        
        epochs_list.append(epoch+1)
        if mask_type == "tail":
            ## for batch-sized weighed averages of dice scores
            dice_sum = {t: 0.0 for t in poss_thresh}
            dice_n = {t: 0 for t in poss_thresh}
        elif mask_type == "hspc":
            epoch_counts = {t: {"tp": 0, "fp": 0, "fn": 0} for t in poss_thresh}

        for idx, (img, mask, image_path, padding, wh_og_dim, cht_binary, wgt_map) in enumerate(tqdm(train_loader, position=0, leave=True)):
            ## start of step!
            step_start = time.perf_counter()          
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
                if loss_weightmap_use and not warned_uniform_weightmap:
                    all_ones = bool(torch.all(wgt_map == 1).item())
                    has_hspc_annotations = bool(torch.any(mask > 0).item())
                    if all_ones and has_hspc_annotations:
                        msg = (
                            "[WMAP] First HSPC training batch has annotations but all-one weight maps. "
                            "This usually means *_weight.npy files were not found and ones were substituted "
                            "for annotated patches."
                        )
                        if require_hspc_weightmap:
                            raise RuntimeError(msg)
                        print(f"WARNING: {msg}")
                        warned_uniform_weightmap = True
                if debug_weightmap and idx < debug_weightmap_max:
                    print(
                        f"[WMAP][train-loop] batch={idx} mask_type={mask_type} "
                        f"use_weightmap={loss_weightmap_use} "
                        f"shape={tuple(wgt_map.shape)} min={float(wgt_map.min().item()):.4f} "
                        f"max={float(wgt_map.max().item()):.4f} mean={float(wgt_map.mean().item()):.4f}"
                    )
                    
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
                ap_metrics_df, _, _ = compare_instance_seg(y_pred=y_pred, 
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
            

            train_running_loss += loss.item()
            train_running_dc += dc.item()
            
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ## end of tracking step!!
            tracker.record_step(step_start=step_start, samples_in_batch=int(img.shape[0]))
        
        train_loss = train_running_loss / (idx + 1)
        train_dc = train_running_dc / (idx + 1)
        
        train_losses.append(train_loss)
        train_dcs.append(train_dc) 
        
        model.eval()
        test_running_loss = 0
        test_running_dc = 0
        test_running_cell_perc = 0
        n_cell_batches = 0
        with torch.no_grad():
            for idx, (img, mask, image_path, padding, wh_og_dim, cht_binary, wgt_map) in enumerate(tqdm(test_loader, position=0, leave=True)):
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
                    dice_by_thresh = dice_by_threshold(y_pred, mask, poss_thresh)
                    for t, score in dice_by_thresh.items(): ## multiply by batch size
                        dice_sum[t] += score * mask.shape[0]
                        dice_n[t]   += mask.shape[0]
                        
                if mask_type == "hspc":
                    ap_metrics_df, _, _ = compare_instance_seg(
                                          y_pred=y_pred, 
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

                test_running_loss += loss.item()
                test_running_dc += dc.item()
                
            test_loss = test_running_loss / (idx + 1)
            test_dc = test_running_dc / (idx + 1)

        test_losses.append(test_loss)
        test_dcs.append(test_dc)

        print("-" * 30)
        print(f"Training Loss EPOCH {epoch + 1}: {train_loss:.4f}")
        print(f"Training DICE EPOCH {epoch + 1}: {train_dc:.4f}")
        print("\n")
        print(f"Validation Loss EPOCH {epoch + 1}: {test_loss:.4f}")
        print(f"Validation DICE EPOCH {epoch + 1}: {test_dc:.4f}")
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

        ## counts the number of times -- has not improved
        if epoch == 0:
            min_test_loss = min(test_losses) # making sure doesnt take current one
        else:
            min_test_loss = min(test_losses[:-1]) # making sure doesnt take current one
  
        if best_score > comp_score:
            torch.save(model.state_dict(), best_model_path)
            comp_score = best_score
            best_global_t = best_t
            tracker.maybe_mark_best(monitored_metric_value=float(best_score), maximize=True)            
            
        if test_loss < min_test_loss:
            n_stagnent = 0
        else:
            n_stagnent += 1
        if n_stagnent >= number_non_improve:
            print(f"Epoch {epoch + 1} complete. Best loss: {min_test_loss:.4f}")
            tracker.end_epoch()
            stop_reason = "f1_early_stopping"
            break ## stop the training
        tracker.end_epoch()
        
    ## unique_model_path
    model_path = os.path.join(output_path,save_pth)

    ## Saving the model
    torch.save(model.state_dict(), model_path)
    
    if mask_type == "tail":
        model.load_state_dict(torch.load(best_model_path))

        per_image_rows = []
        for idx, (img, mask, image_path, padding, wh_og_dim, cht_binary, wgt_map) in enumerate(tqdm(test_loader, position=0, leave=True)):
            
            img = img.float().to(device)
            mask = mask.float().to(device)
  
            # forward (same logic you already use)
            B, C, H_before, W_before = img.shape
            if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                og_size = (int(post_proc_rescale), int(post_proc_rescale))
                img_in = F.interpolate(img, size=og_size, mode="bilinear", align_corners=False)
            else:
                img_in = img
    
            y_pred_small = model(img_in)
    
            if post_proc_rescale is not None and int(post_proc_rescale) != int(H_before):
                y_pred = F.interpolate(y_pred_small, size=(H_before, W_before), mode="bilinear", align_corners=False)
            else:
                y_pred = y_pred_small
            
            # padding tensors
            lefts, tops, rights, bottoms = padding[0], padding[1], padding[2], padding[3]
            
            for i in range(img.shape[0]):
                single_padding = (
                    int(lefts[i].item()),
                    int(tops[i].item()),
                    int(rights[i].item()),
                    int(bottoms[i].item()),
                )
                single_dice = _dice_at_threshold(y_pred[i], mask[i], thr=float(best_global_t), device=device)
                cell_frac = compute_detected_cell_percentage(
                    mask=y_pred[i],
                    image_path=image_path[i],
                    padding=single_padding,
                    threshold=float(best_global_t),
                )
                per_image_rows.append({
                    "image": os.path.basename(image_path[i]),
                    "best_threshold": float(best_global_t),
                    "single_dice": float(single_dice),
                    "cell_detected_frac": None if cell_frac is None else float(cell_frac),
                    "epoch": epoch
                })
                
        per_img_best_df = pd.DataFrame(per_image_rows)
        per_img_best_df.to_csv(os.path.join(output_path, per_img_save_name), index=False)                        


    # creating polar structure 
    df_loss_dc_export = pl.DataFrame({
        "epochs_list": epochs_list,
        "train_loss": train_losses,
        "test_loss": test_losses,
        "train_dc": train_dcs,
        "test_dc": test_dcs
    })
  
    ## unique output path for csv 
    metric_output_path = os.path.join(output_path,metric_csv)
    ap_metrics_output_path = os.path.join(output_path,ap_metrics_csv)
  
    # save the polars df as a csv
    df_loss_dc_export.write_csv(metric_output_path)
    print(f"Sucessful Loss/DICE csv {os.path.exists(metric_output_path)}")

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
        "date":  mdy, 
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

        # output paths
        "model_path": model_path,
        "best_model_path": best_model_path,
        "metric_csv": metric_output_path,
        "ap_metrics_csv": ap_metrics_output_path
    }
    training_summary = tracker.finalize(
            preprocess_seconds=preprocess_seconds,
            disk_bytes=directory_size_bytes(root_dir),
            batch_size=batch_size,
            trainable_params=count_trainable_parameters(model),
            stop_reason=stop_reason,
        )
    save_dict["training_metrics_summary"] = training_summary   
        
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
      
