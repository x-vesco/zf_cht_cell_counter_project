import os
from pathlib import Path
from statistics import stdev

import numpy as np
import pandas as pd
import torch
from PIL import Image

from skimage.measure import regionprops
from skimage.segmentation import relabel_sequential
from typing import Optional
from zf_cht_cell_counter.eval.metrics import average_precision
from zf_cht_cell_counter.utils.image_check import check_sigmoid, is_instance_label
from zf_cht_cell_counter.utils.viz import randomized_label_map, map_tp_fp_fn
from zf_cht_cell_counter.postproc.segment import segment_cells_watershed_from_probs_rel
from zf_cht_cell_counter.training.weight_adj_area import calc_med_cell_p95

## function for instance segmenation approaches 
def compare_instance_seg(y_pred, 
                         img, 
                         mask, 
                         image_path, 
                         cht_binary, 
                         thresholds, 
                         epoch, 
                         train_test,
                         cellprob_thresholds: list  = [0.5],
                         med_cell_area: float = 9, 
                         ninety_five_perc_area: float = 14, 
                         rgb_to_grey: str = "stdgreyconv",
                         save_prob_maps = False,
                         save_inst_maps: bool = False,                         
                         save_fps_dir = None, 
                         metric_extras: Optional[dict] = None,
                         ap_region_mask=None,
                         inst_seg_type_for_saving: str = "fps",
                         instance_seg_pathway: str = "legacy"):
    '''
    Args:
        y_pred (): binary segmentation probability map
        img (tensor): the original image 
        mask (tensor): ground-truth HSPC segmentation
        image_path (str): image's filepath
        cht_binary (): binary 1=cht, 0=bg
        thresholds (list of ints): I.O.U >= thresholds for metrics (ap, tp, fn, fp)
        epoch (int): epoch in training loop
        train_test (str): training or testing loop
        med_cell_area (flt): mean size of cells 
                              for training: calculated from true masks 
                              for testing:  taken from batch calculation
        ninety_five_perc_area (flt): 95th percentile in cell size
        save_prob_maps (bol): save probability maps of model
        save_fps_dir (str): directory to save images of instance segementation procured 
                            through CC and FPS proccesses
        metric_extras Optional[dict]: extra key/value pairs appended to each metric row
        ap_region_mask: optional region-of-interest mask(s) used to compute
                            additional AP/TP/FP/FN metrics inside/outside region.                      
    inst_seg_type_for_saving (str): which instance map to save/visualize when predictions are probabilities.                            
    Output:
        metrics_df (): metrics (ap, tp, fn, fp) in df by threshold and instance seg approach
    '''
    all_metrics = [] ## where all dictionaries will be appended to
    cell_areas = [] ## all cell areas

    ## for generalist comparision!! 
    is_single_item = isinstance(image_path, (str, Path))
    if is_single_item:
        iterator = [(y_pred, img, mask, str(image_path), cht_binary)]
    else:
        if mask is not None and cht_binary is not None:
            iterator = zip(y_pred, img, mask, image_path, cht_binary)
        elif mask is not None and cht_binary is None:
            iterator = zip(y_pred, img, mask, image_path)
        elif mask is None and cht_binary is not None:
            iterator = zip(y_pred, img, image_path, cht_binary)
        else:
            iterator = zip(y_pred, img, image_path)

    metric_extras = metric_extras or {}
    if inst_seg_type_for_saving not in {"fps", "connected_comp", "watershed_min_4"}:
        raise ValueError("inst_seg_type_for_saving must be one of: fps, connected_comp, watershed_min_4")
      
    if ap_region_mask is not None:
        if is_single_item:
            region_mask_iter = [ap_region_mask]
        else:
            region_mask_iter = ap_region_mask
    else:
        region_mask_iter = None

    for idx, items in enumerate(iterator):
        if len(items) == 5:
            ypd, ig, mk, im_pth, cht_bin = items
        elif len(items) == 4:
            if mask is not None and cht_binary is None:
                ypd, ig, mk, im_pth = items
                cht_bin = None
            else:
                ypd, ig, im_pth, cht_bin = items
                mk = None
        else:
            ypd, ig, im_pth = items
            mk = None
            cht_bin = None
        
        ## img/mask vars must be np.arrays
        img_name = os.path.basename(im_pth)
            
        ## img/mask/cht_binary vars must be np.arrays
        if isinstance(ig, torch.Tensor):
            img_np = ig.cpu().numpy().squeeze() ## squeeze so no (1,1024,1024)
        elif isinstance(ig, np.ndarray):
            img_np = ig.squeeze()
        else:
            raise TypeError("image type is {type(ig)} not np.ndarray or .Tensor")   

        img_np = np.array(img_np, copy=False, order="C")
        if not img_np.flags.writeable:
            img_np = img_np.copy(order="C")
            
        if mk is not None:
            if isinstance(mk, torch.Tensor):
                mask_np = mk.cpu().numpy().squeeze()
            elif isinstance(mk, np.ndarray):
                mask_np = mk.squeeze()
            else:
                raise TypeError("mask_np type is {type(mk)} not np.ndarray or .Tensor")   
                  ## since cropping -- need to relabel the crops
            if not np.issubdtype(mask_np.dtype, np.integer):
                mask_np = mask_np.astype(np.int32, copy=False)
                
            mask_np = np.array(mask_np, copy=True, order="C")
            mask_np, _, _ = relabel_sequential(mask_np)
        if cht_bin is not None:
            if isinstance(cht_bin, torch.Tensor):
                cht_binary_np = cht_bin.cpu().numpy().squeeze()
            elif isinstance(cht_bin, np.ndarray):
                cht_binary_np = cht_bin
            else:
                raise TypeError("cht binary type is {type(cht_bin)} not np.ndarray or .Tensor")   
            cht_binary_np = cht_binary_np.squeeze()
            if cht_binary_np.ndim == 3:
                if cht_binary_np.shape[0] == 1:      # (1,H,W)
                    cht_binary_np = cht_binary_np[0]
                elif cht_binary_np.shape[-1] == 1:   # (H,W,1)
                    cht_binary_np = cht_binary_np[..., 0]
                else:
                    raise ValueError(f"Expected single-channel mask, got shape {cht_binary_np.shape}")
            if cht_binary_np.ndim != 2:
                raise ValueError(f"Expected 2D mask after squeezing, got shape {cht_binary_np.shape}")
            if np.issubdtype(cht_binary_np.dtype, np.floating):
                cht_binary_np = np.rint(cht_binary_np).astype(np.int32, copy=False)

            cht_binary_np = np.array(cht_binary_np, copy=False, order="C")
            if not cht_binary_np.flags.writeable:
                cht_binary_np = cht_binary_np.copy(order="C")
                
            cht_binary_np = (cht_binary_np > 0).astype(np.uint8)
        else:
            cht_binary_np = None

        if isinstance(ypd, torch.Tensor):
            y_probs = check_sigmoid(ypd)
            y_probs = y_probs.detach().cpu().numpy()  ## cleaning up y_pred to be binary label
            y_probs = y_probs.squeeze()
        elif isinstance(ypd, np.ndarray):
            y_probs = ypd.squeeze()
        else:
            raise TypeError("y_probs map type is {type(ypd)} not np.ndarray or .Tensor")   
        
        if save_prob_maps:
            probs_path = str(Path(im_pth).with_suffix("")) + "_probs.npy"
            np.save(probs_path, y_probs)
            assert os.path.exists(probs_path), f"probs_path {probs_path} did not save"

        if mk is not None:
            print(
                f"[compare_instance_seg] file={img_name} "
                f"pred_shape={y_probs.shape} gt_shape={mask_np.shape} "
                f"pred_is_instance={is_instance_label(y_probs)} "
                f"gt_ids={max(len(np.unique(mask_np)) - 1, 0)}"
            )
            

        if cht_bin is not None and y_probs.shape != cht_binary_np.shape:
            raise ValueError(f"predicted labels {y_probs.shape} and CHT masks {cht_binary_np.shape} must be same shape")

        region_mask_np = None
        if region_mask_iter is not None:
            if not isinstance(region_mask_iter, (list, tuple)):
                raise TypeError("ap_region_mask must be an array for single item or list/tuple for batches")
            if idx >= len(region_mask_iter):
                raise ValueError("ap_region_mask has fewer items than input batch")
            region_mask_np = np.asarray(region_mask_iter[idx]).squeeze()
            if region_mask_np.shape != y_probs.shape:
                raise ValueError(
                    f"ap_region_mask shape {region_mask_np.shape} must match prediction shape {y_probs.shape}"
                )
        if is_instance_label(y_probs):
            inst_seg = y_probs
            if cht_bin is not None:
                if isinstance(cht_binary_np, np.ndarray):
                  inst_seg[cht_binary_np == 0] = 0

            if save_inst_maps:
                inst_path = str(Path(im_pth).with_suffix("")) + "_inst.npy"
                np.save(inst_path, inst_seg.astype(np.int32, copy=False))
                
            if mk is None:
                print(f"min: {np.min(inst_seg)} max: {np.max(inst_seg)}")

                all_max_feret_diams = []
                all_min_ax_lens = []
                for i in regionprops(inst_seg):
                    all_max_feret_diams.append(i.feret_diameter_max) 
                    all_min_ax_lens.append(i.minor_axis_length) ## approx lower minimum
                sd_max_feret = stdev(all_max_feret_diams) if len(all_max_feret_diams) > 1 else None
                sd_min_ax_len = stdev(all_min_ax_lens) if len(all_min_ax_lens) > 1 else None
                avg_max_feret = sum(all_max_feret_diams) / len(all_max_feret_diams) if len(all_max_feret_diams) > 0 else None
                avg_min_ax_len = sum(all_min_ax_lens) / len(all_min_ax_lens) if len(all_min_ax_lens) > 0 else None
                cell_count = len(np.unique(inst_seg)) - 1 
                cell_max = np.max(inst_seg)
                metric_dict = {
                  "file": img_name,
                  "method": "connected_comp_fps",
                  "cellprob_threshold": float("nan"),
                  "cell_count": cell_count,
                  "sd_max_feret": sd_max_feret,
                  "sd_min_ax_len": sd_min_ax_len,
                  "avg_max_feret": avg_max_feret,
                  "avg_min_ax_len": avg_min_ax_len,
                }
                all_metrics.append(metric_dict)
            else:    
                for thresh in thresholds:
                    ap_vals = average_precision(
                        mask_np,
                        inst_seg,
                        threshold=thresh,
                        region_mask=region_mask_np,
                        return_subregion_metrics=region_mask_np is not None,
                    )
                    if region_mask_np is not None:
                        ap, tp, fp, fn, ap_sub = ap_vals
                    else:
                        ap, tp, fp, fn = ap_vals
                        ap_sub = None
                    ap, tp, fp, fn = map(float, (ap, tp, fp, fn))
                    if tp == 0 and fp == 0 and fn == 0:
                        pred_ids = max(len(np.unique(inst_seg)) - 1, 0)
                        gt_ids = max(len(np.unique(mask_np)) - 1, 0)
                        print(
                            f"[compare_instance_seg][DEBUG zero-counts] file={img_name} "
                            f"thresh={thresh} pred_ids={pred_ids} gt_ids={gt_ids} "
                            f"pred_minmax=({np.min(inst_seg)}, {np.max(inst_seg)}) "
                            f"gt_minmax=({np.min(mask_np)}, {np.max(mask_np)})"
                        )
                        
                    metric_dict = {
                        "file": img_name,
                        "threshold": thresh,
                        "cellprob_threshold": float("nan"),
                        "epoch": epoch,
                        "inst_seg_type": "NA",
                        "train_test": train_test,
                        "ap": ap,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn
                        }
                    if ap_sub is not None:
                        metric_dict.update({
                            "ap_in_cht": float(ap_sub["ap_in_region"]),
                            "tp_in_cht": float(ap_sub["tp_in_region"]),
                            "fp_in_cht": float(ap_sub["fp_in_region"]),
                            "fn_in_cht": float(ap_sub["fn_in_region"]),
                            "ap_out_cht": float(ap_sub["ap_out_region"]),
                            "tp_out_cht": float(ap_sub["tp_out_region"]),
                            "fp_out_cht": float(ap_sub["fp_out_region"]),
                            "fn_out_cht": float(ap_sub["fn_out_region"]),
                        })
                    metric_dict.update(metric_extras)                        
                    all_metrics.append(metric_dict)
                    
            metrics_df = pd.DataFrame(all_metrics) ## df with all results per batch 
        else:  
            ## make sure only predicted cells are in cht  
            for cell_prob in cellprob_thresholds:
                cc_label_mask, watershed_mask, fps_mask = segment_cells_watershed_from_probs_rel(
                                                          img_np=img_np,
                                                          y_probs=y_probs,
                                                          cell_prob=cell_prob, ##iterate thru
                                                          cht_binary_np=cht_binary_np,
                                                          med_cell_area=med_cell_area,
                                                          ninety_five_perc_area=ninety_five_perc_area,
                                                          pathway=instance_seg_pathway                                                          
                                                          )
                
                if save_inst_maps and float(cell_prob) == float(cellprob_thresholds[0]):
                    inst_path = str(Path(im_pth).with_suffix("")) + "_inst.npy"
                    save_map_lookup = {"fps": fps_mask, "connected_comp": cc_label_mask, "watershed_min_4": watershed_mask}
                    np.save(inst_path, save_map_lookup[inst_seg_type_for_saving].astype(np.int32, copy=False))
                    
                if mk is None:
                    save_map_lookup = {"fps": fps_mask, "connected_comp": cc_label_mask, "watershed_min_4": watershed_mask}
                    selected_inst = save_map_lookup[inst_seg_type_for_saving]
                    select_cellseg = regionprops(selected_inst)
                    
                    all_max_feret_diams = []
                    all_min_ax_lens = []
                    for f in select_cellseg:
                        all_max_feret_diams.append(f.feret_diameter_max) 
                        all_min_ax_lens.append(f.minor_axis_length) ## approx lower minimum
                    sd_max_feret = stdev(all_max_feret_diams) if len(all_max_feret_diams) > 1 else None
                    sd_min_ax_len = stdev(all_min_ax_lens) if len(all_min_ax_lens) > 1 else None
                    avg_max_feret = sum(all_max_feret_diams) / len(all_max_feret_diams) if len(all_max_feret_diams) > 0 else None
                    avg_min_ax_len = sum(all_min_ax_lens) / len(all_min_ax_lens) if len(all_min_ax_lens) > 0 else None
                    cell_count = len(np.unique(selected_inst)) - 1 
                    cell_max = np.max(selected_inst)
                    metric_dict = {
                      "file": img_name,
                      "method": "connected_comp_fps",
                      "instance_seg_pathway": instance_seg_pathway,                      
                      "cellprob_threshold": cell_prob,
                      "cell_count": cell_count,
                      "sd_max_feret": sd_max_feret,
                      "sd_min_ax_len": sd_min_ax_len,
                      "avg_max_feret": avg_max_feret,
                      "avg_min_ax_len": avg_min_ax_len,
                    }
                    metric_dict.update(metric_extras)                    
                    all_metrics.append(metric_dict)
      
                else:    
                    inst_masks =  {
                    "connected_comp": cc_label_mask,
                    "watershed_min_4": watershed_mask,
                    "fps": fps_mask,
                    }
                    
                    for name, array in inst_masks.items(): 
                        for thresh in thresholds:
                            ap_vals = average_precision(
                                mask_np,
                                array,
                                threshold=thresh,
                                region_mask=region_mask_np,
                                return_subregion_metrics=region_mask_np is not None,
                            )
                            if region_mask_np is not None:
                                ap, tp, fp, fn, ap_sub = ap_vals
                            else:
                                ap, tp, fp, fn = ap_vals
                                ap_sub = None
                            ap, tp, fp, fn = map(float, (ap, tp, fp, fn))

                            metric_row = {
                                "file": img_name,
                                "threshold": float(thresh),
                                "cellprob_threshold": float(cell_prob),
                                "epoch": int(epoch),
                                "inst_seg_type": name,
                                "instance_seg_pathway": instance_seg_pathway,                                
                                "train_test": train_test,
                                "ap": ap,
                                "tp": tp,
                                "fp": fp,
                                "fn": fn,                            
                                }
                            if ap_sub is not None:
                                metric_row.update({
                                    "ap_in_cht": float(ap_sub["ap_in_region"]),
                                    "tp_in_cht": float(ap_sub["tp_in_region"]),
                                    "fp_in_cht": float(ap_sub["fp_in_region"]),
                                    "fn_in_cht": float(ap_sub["fn_in_region"]),
                                    "ap_out_cht": float(ap_sub["ap_out_region"]),
                                    "tp_out_cht": float(ap_sub["tp_out_region"]),
                                    "fp_out_cht": float(ap_sub["fp_out_region"]),
                                    "fn_out_cht": float(ap_sub["fn_out_region"]),
                                })
                            metric_row.update(metric_extras)
                            all_metrics.append(metric_row)
                            
        if save_fps_dir is not None:
            if is_instance_label(y_probs):
                viz_inst = inst_seg
            else:
                save_map_lookup = {"fps": fps_mask, "connected_comp": cc_label_mask, "watershed_min_4": watershed_mask}
                viz_inst = save_map_lookup[inst_seg_type_for_saving]
            splatter_npy = randomized_label_map(viz_inst)
            splatter_img = Image.fromarray(splatter_npy, mode="RGB")
            
            base_img = Image.open(im_pth)
            if base_img.mode != "RGB":
                base_img = base_img.convert("RGB")
            if splatter_img.mode != "RGB":
                splatter_img = splatter_img.convert("RGB")
        
            base = os.path.splitext(os.path.basename(im_pth))[0]
            splatter_save_path = os.path.join(save_fps_dir, f"{base}_cellseg.png")
            overlap_save_path = os.path.join(save_fps_dir, f"{base}_overlap.png")
        
            w = max(base_img.width, splatter_img.width)
            h = base_img.height + splatter_img.height
        
            canvas = Image.new("RGB", (w, h), (0, 0, 0))
            canvas.paste(base_img, (0, 0))
            canvas.paste(splatter_img, (0, base_img.height))
            canvas.save(splatter_save_path)
        
            canvas.close()
            splatter_img.close()
            if mk is None:
                base_img.close()
    
            if mk is not None:

                if is_instance_label(y_probs):
                    use_gt_mask = inst_seg
                else:
                    save_map_lookup = {"fps": fps_mask, "connected_comp": cc_label_mask, "watershed_min_4": watershed_mask}
                    use_gt_mask = save_map_lookup[inst_seg_type_for_saving]

                ## now trying to put in overlay of tp,fp,fn w/ boudning box etc
                map_tp_fp_fn(
                    gt_masks=use_gt_mask,
                    pred_masks=mask_np,
                    iou_threshold=0.5,
                    tp_color=(0, 158, 115),
                    fp_color=(126, 32, 109),
                    fn_color=(0, 114, 178),
                    roi_style="bbox",
                    alpha = 0.6,
                    background = base_img,
                    save_path = overlap_save_path
                )
                base_img.close()
                
    metrics_df = pd.DataFrame(all_metrics) ## df with all results per batch 
    return metrics_df, med_cell_area, ninety_five_perc_area
