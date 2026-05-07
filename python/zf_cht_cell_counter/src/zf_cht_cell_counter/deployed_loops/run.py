import os 
from datetime import datetime
import numpy as np
import pandas as pd
import polars as pl
from typing import Any, Optional, Literal

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

  ## my modules:
from zf_cht_cell_counter.preproc.datasets import TailDataset, InferenceDataset
import zf_cht_cell_counter.training.model_arch as model_arch

from zf_cht_cell_counter.training.losses import (
  resolve_loss_var_conflict, 
  custom_criterion_loader
)

from zf_cht_cell_counter.eval.metrics import (
  dice_by_threshold, 
  compute_detected_cell_percentage, 
  _dice_at_threshold,
  )

from zf_cht_cell_counter.postproc.mask_resize import gen_original_dimension_mask_batchwise
from zf_cht_cell_counter.eval.instance_compare import compare_instance_seg
from zf_cht_cell_counter.training.losses import compute_pos_weight
from zf_cht_cell_counter.deployed_loops.train import dice_coefficient

from zf_cht_cell_counter.utils.measure_compute import (
    start_inference_record,
    joint_measure_compute,
)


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
    fract_cell_threshold (float): DEPRECIATED -- NOW IF CENTER POINT IS IN CHT Percentage of cell in mask threshold for counting cell as detected in CHT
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
    spec_name = (f"{root_samples_name}_{rgb_to_grey}_{aug_type}_tested_{date_mm_dd_yyyy}_met.csv")
    record = start_inference_record(
        model_name="test_unet",
        input_dir=str(root_dir),
        extra_config={
            "mask_type": mask_type,
            "batch_size": int(batch_size),
            "implementation": implementation,
        },
    )
    processed_images: list[str] = []
    
    metric_save_name = (f"{root_samples_name}_{rgb_to_grey}_{aug_type}_tested_{date_mm_dd_yyyy}_ap_metrics.csv")
    per_img_save_name = (f"{root_samples_name}_{rgb_to_grey}_{aug_type}_tested_{date_mm_dd_yyyy}_per_img_dice_met.csv")
    metric_output_csv = os.path.join(output_path,metric_save_name)
    spec_output_csv = os.path.join(output_path,spec_name)
    meutput_csv = os.path.join(output_path,metric_save_name)

    per_image_dice_best_csv = os.path.join(output_path,per_img_save_name)
    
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
                    compute_pos_weight=compute_pos_weight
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
    per_image_rows = []   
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
        for idx, (img, mask, image_path, padding, wh_og_dim, cht_binary, wgt_map) in enumerate(tqdm(test_loader, position=0, leave=True)):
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
                lefts, tops, rights, bottoms = padding[0], padding[1], padding[2], padding[3]
                print(f"\n[Batch {idx}] Average Dice by threshold:")
                
                dice_by_thresh = dice_by_threshold(y_pred, mask, cellprob_thresholds)
                for t, score in dice_by_thresh.items(): ## multiply by batch size
                    dice_sum[t] += score * mask.shape[0]
                    dice_n[t]   += mask.shape[0]
                
            if mask_type == "hspc":
                ap_metrics_df, _, _ = compare_instance_seg(y_pred=y_pred, 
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
    elif mask_type == "tail":
        # second pass -  per-image metrics at best_t 
        per_image_rows = []
        with torch.no_grad():
            for (img, mask, image_path, padding, wh_og_dim, cht_binary, wgt_map) in tqdm(test_loader, desc="Per-image @ best_t"):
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
        
                    single_dice = _dice_at_threshold(y_pred[i], mask[i], thr=best_t, device=device)
        
                    cell_frac = compute_detected_cell_percentage(
                        mask=y_pred[i],
                        image_path=image_path[i],
                        padding=single_padding,
                        threshold=float(best_t),
                    )
        
                    per_image_rows.append({
                        "image": os.path.basename(image_path[i]),
                        "best_threshold": float(best_t),
                        "single_dice": float(single_dice),
                        "cell_detected_frac": None if cell_frac is None else float(cell_frac),
                    })
        
        per_img_best_df = pd.DataFrame(per_image_rows)
        per_img_best_df.to_csv(per_image_dice_best_csv, index=False)
        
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
             save_inst_maps: bool = False,             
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

    record = start_inference_record(
        model_name="run_unet",
        input_dir=str(root_dir),
        extra_config={
            "mask_type": mask_type,
            "batch_size": int(batch_size),
            "implementation": implementation,
            "cellprob_threshold": float(cellprob_threshold),
        },
    )
    processed_images: list[str] = []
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
        for idx, (img, path, padding, wh_og_dim) in enumerate(tqdm(inf_loader, position=0, leave=True)):

            processed_images.extend([str(p) for p in path])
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

            ap_metrics_df, _, _ = compare_instance_seg(y_pred=y_pred, 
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
                                  save_inst_maps = save_inst_maps,                                  
                                  save_fps_dir = None,
                                  )
            ap_dfs.append(ap_metrics_df)
        metrics_df = pd.concat(ap_dfs)    
        metrics_df.to_csv(metric_output_csv, index=False)
        
    elif mask_type == "tail":
        for idx, (img, paths, padding, wh_og_dim) in enumerate(tqdm(inf_loader, position=0, leave=True)):
            processed_images.extend([str(p) for p in paths])
            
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

            gen_original_dimension_mask_batchwise(y_pred = y_pred, 
                                                        paths = paths, 
                                                        padding = padding, 
                                                        wh_og_dim = wh_og_dim, 
                                                        cellprob_threshold=cellprob_threshold)
    else:
        raise ValueError("mask_type needs to be hspc or tail: {mask_type}")

    joint_measure_compute(
        rec=record,
        n_images=len(processed_images),
        outputs=processed_images,
        out_path=os.path.join(output_path, "infer_record_run_unet.json"),
    )
    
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
        for img, path, padding, wh_og_dim in small_loader:
            y_pred = small_runner(img.float())
            gen_original_dimension_mask_batchwise(
                y_pred=y_pred, 
                paths=path, 
                padding=padding, 
                wh_og_dim=wh_og_dim, 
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
        for img, path, padding, wh_og_dim in large_loader:
            y_pred = large_runner(img.float())
            gen_original_dimension_mask_batchwise(
                y_pred=y_pred, 
                paths=path, 
                padding=padding, 
                wh_og_dim=wh_og_dim, 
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
        for img, path, padding, wh_og_dim in between_loader:
            y_pred = between_runner(img.float())
            gen_original_dimension_mask_batchwise(
                y_pred=y_pred, 
                paths=path, 
                padding=padding, 
                wh_og_dim=wh_og_dim, 
                cellprob_threshold=large_cellprob_threshold, 
                down_path = split_between_dir)
