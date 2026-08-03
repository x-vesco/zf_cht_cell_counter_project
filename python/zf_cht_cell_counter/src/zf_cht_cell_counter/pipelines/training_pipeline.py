import argparse
import os
import subprocess
import getpass
from pathlib import Path
from textwrap import dedent
from typing import Iterable, Union, List, Literal, Optional
import pandas as pd

def count_imgs(d, ext: str):
    d = Path(d)
    if not d.is_dir():
        return 0
    ext = ext.lower()
    return sum(
        1
        for p in d.iterdir()
        if p.is_file()
        and p.suffix.lower() == ext
        and not p.name.lower().endswith(("_mask" + ext, "_cellseg" + ext, "_full" + ext))
    )

def list_images(
    path: Union[str, Path],
    extensions: Iterable[str] = (".png", ".npy"),
    mask_suffixes: Iterable[str] = ("_mask", "_cellseg", "_full", "_seg", "_weight", "_norm"),
    ) -> List[str]:
    """
    Return a sorted list of full filepaths.
      - If `path` is a dir: list files with specified extensions (non-recursive),
        excluding files ending with any of {mask_suffix}{ext}.
      - If `path` is a file: include only if it matches the filters.
      - If `path` doesn't exist: return [].
    """
    p = Path(path)
    exts = {e.lower() for e in extensions}

    # Normalize mask suffixes to a tuple of lowercase strings
    if isinstance(mask_suffixes, (str, bytes)):
        suffixes = (mask_suffixes.lower(),)
    else:
        suffixes = tuple(s.lower() for s in mask_suffixes)

    def ok_file(fp: Path) -> bool:
        if not fp.is_file():
            return False
        ext = fp.suffix.lower()
        if ext not in exts:
            return False
        name = fp.name.lower()
        # exclude e.g. *_mask.png or *_cellseg.png or *_full.png
        if any(name.endswith(s + ext) for s in suffixes):
            return False
        return True

    if p.is_file():
        return [str(p.resolve())] if ok_file(p) else []
    if p.is_dir():
        files = [fp for fp in p.glob("*") if ok_file(fp)]
        files.sort(key=lambda x: x.name.lower())
        return [str(fp.resolve()) for fp in files]



def _max_dim(x):
    if x is None: 
        return None
    if isinstance(x, dict):
        return int(max(x.values()))
    return int(x)

  ## command line interface executed code 
def cli(args):
  
    import json
    import shutil
    from datetime import datetime

    import numpy as np
    import getpass
    
    ## loading in all functions to complete pipeline
    from zf_cht_cell_counter.preproc.splitting import png_train_test_part
    from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
    from zf_cht_cell_counter.postproc.assemble import assemble_probs_per_dir
    from zf_cht_cell_counter.deployed_loops.train import train_unet
    from zf_cht_cell_counter.deployed_loops.run import test_unet, run_unet
    from zf_cht_cell_counter.utils.file_io import copy_new_dir
    from zf_cht_cell_counter.utils.nd2_io import export_nd2_channel_mips
    from zf_cht_cell_counter.training.weight_adj_area import resize_patch_height_by_cell
    from zf_cht_cell_counter.config.model_setup import load_pipeline_cfg

    if args.cht_starting_model == "none":
        args.cht_starting_model = None
    if args.hspc_starting_model == "none":
        args.hspc_starting_model = None
    
    ## safe defaults
    retrained_large_cht_model_path = None
    large_cht_high_threshold = None
    
    ## create needed directories
    img_dir = Path(args.img_dir).expanduser().resolve()
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir).expanduser().resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    ## way to load in all the model params!!
    cfg = load_pipeline_cfg(args)
    
    ## our model paths -- will be NoneType if starting_model == None for type
    cht_model_path = cfg.cht.checkpoint_path  # Optional[Path]
    large_cht_model_path = cfg.cht_large.checkpoint_path if cfg.cht_large else None
    hspc_model_path = cfg.hspc.checkpoint_path
    patch_height = cfg.geometry.patch_height   # Optional[int]
    cht_final_dim_cfg = cfg.geometry.cht_final_dim
    cht_final_dim_max = _max_dim(cht_final_dim_cfg)
    
    ## creating cutoff
    cutoff_prem = cfg.geometry.cutoff
    route_cutoff = cutoff_prem[0] if isinstance(cutoff_prem, tuple) else cutoff_prem
    cutoff = int(route_cutoff) if route_cutoff is not None else None

    # hspc priors from cfg (may be None)
    med_cell_area = cfg.hspc.med_cell_area
    ninety_five_perc_area = cfg.hspc.ninety_five_perc_area

    if args.cht_nd2_chan is not None:
        needed_exts = ("_seg.npy", ".json")
    else:
        needed_exts = ("_seg.npy", ".json")

    copy_new_dir(img_dir, inf_dir, needed_exts = needed_exts)
    
    print("First: Training for the CHT region")
    png_train_test_part(Path(inf_dir),
                            Path(inf_dir) / "full_img_split",
                            perc_test = args.perc_test,
                            perc_val = args.perc_val,
                            max_dim = cutoff,
                            nd2_chan = args.cht_nd2_chan)
                            
    retrained_cht_model_path = train_unet(
        root_dir=inf_dir / "full_img_split",
        model_path=model_dir,
        output_path=inf_dir,
        aug_type=cfg.cht.aug_type,
        rgb_to_grey=cfg.cht.rgb_to_grey,
        train_aug_multiply=args.cht_train_aug_multiply,  
        batch_size=args.cht_batch_size,
        learning_rate=args.cht_lr,
        epochs=100,
        fract_cell_threshold=0.7,
        needs_interpol=False,
        mask_type="tail",
        implementation=cfg.cht.architecture, 
        weighted_BCEWithLogitsLoss=True,
        starting_model=cfg.cht.checkpoint_path, 
        number_non_improve=args.cht_number_non_improve,
        nd2_chan=args.cht_nd2_chan,
        nd2_rgb_index=args.nd2_rgb_index,
    )
                                  
    print(f"New model state directory located at {retrained_cht_model_path}")                       
    ## test UNET and prints out and saves highest threshold for CHT model
    cht_high_threshold = test_unet(
        model_path=retrained_cht_model_path,
        root_dir=inf_dir / "full_img_split",
        output_path=inf_dir,
        aug_type=cfg.cht.aug_type,
        rgb_to_grey=cfg.cht.rgb_to_grey,
        batch_size=args.cht_batch_size,
        fract_cell_threshold=0.7,
        needs_interpol=False,
        mask_type="tail",
        weighted_BCEWithLogitsLoss=True,
        implementation=cfg.cht.architecture,
        save_prob_maps=False,
        cellprob_thresholds=np.arange(0.2, 1.00, 0.05).round(2).tolist(),
        validation=False,
        nd2_chan=args.cht_nd2_chan,
        nd2_rgb_index=args.nd2_rgb_index,
    )
                                      
    if (Path(inf_dir) / "full_img_split" / "large_imgs").is_dir() and any((Path(inf_dir) / "full_img_split" / "large_imgs").glob("*.png")):
        if args.cht_nd2_chan is not None:
            raise ValueError("provided .nd2 paths, which currently do not support splitting into large image cht segmentation training")
        ## now fine-tune 2048 max model to focus on larger images 
        png_train_test_part(Path(inf_dir) / "full_img_split" / "large_imgs",
                                Path(inf_dir) / "full_img_split" / "large_img_split",
                                perc_test = args.perc_test,
                                perc_val = args.perc_val,
                                max_dim = None)
                                
        retrained_large_cht_model_path=train_unet(root_dir = Path(inf_dir) / "full_img_split" / "large_img_split",
                                                  model_path = model_dir,
                                                  output_path = inf_dir,
                                                  aug_type= args.cht_aug_type,
                                                  rgb_to_grey=args.cht_rgb_to_grey,
                                                  train_aug_multiply = args.cht_train_aug_multiply,
                                                  batch_size = args.cht_batch_size,
                                                  learning_rate = args.cht_lr,
                                                  epochs = 100,
                                                  fract_cell_threshold=0.7,
                                                  needs_interpol = False,
                                                  mask_type = "tail",
                                                  implementation = args.cht_model_architecture,
                                                  weighted_BCEWithLogitsLoss = True,
                                                  starting_model = large_cht_model_path,
                                                  number_non_improve = args.cht_number_non_improve,
                                                  nd2_chan = args.cht_nd2_chan,
                                                  nd2_rgb_index = args.nd2_rgb_index
                                                      )
        print(f"New model state directory located at {retrained_large_cht_model_path}")                        
        print("Runnning on the oversized images")
        large_cht_high_threshold = test_unet(model_path = retrained_large_cht_model_path,
                                                              root_dir = Path(inf_dir) / "full_img_split" / "large_img_split",  
                                                              output_path = Path(args.inf_dir),
                                                              aug_type = args.cht_aug_type,
                                                              rgb_to_grey = args.cht_rgb_to_grey, 
                                                              batch_size = args.cht_batch_size,
                                                              fract_cell_threshold = 0.7,
                                                              needs_interpol = False,
                                                              mask_type = "tail",
                                                              weighted_BCEWithLogitsLoss = True, 
                                                              implementation = args.cht_model_architecture, 
                                                              save_prob_maps = False, 
                                                              cellprob_thresholds = np.arange(0.2, 1.00, 0.05).round(2).tolist(),
                                                              validation = False, 
                                                              nd2_chan = args.cht_nd2_chan,
                                                              nd2_rgb_index = args.nd2_rgb_index
                                                              )
        for t in ("train", "test", "validation"):
            all_img_group = inf_dir / "full_img_split" /  t
            large_img_group = inf_dir / "full_img_split" / "large_img_split"/ t
            if large_img_group.exists() and all_img_group.exists():
                shutil.copytree(large_img_group, all_img_group, dirs_exist_ok=True) 
            print(f"Processing: {t} images")

    if args.mode.lower() == "tail":
        print("Mode=tail: generating CHT masks only")
        if retrained_large_cht_model_path is not None:
            large_thr = float(large_cht_high_threshold if large_cht_high_threshold is not None else cht_high_threshold)
    
            run_split_cht_unet(
                root_dir=inf_dir / "full_img_split" / "validation",
                small_model_path=retrained_cht_model_path,
                large_model_path=retrained_large_cht_model_path,
                cutoff=cutoff,
    
                small_model_rgb_to_grey=cfg.cht.rgb_to_grey,
                large_model_rgb_to_grey=cfg.cht.rgb_to_grey,
                small_model_aug_type=cfg.cht.aug_type,
                large_model_aug_type=cfg.cht.aug_type,
    
                batch_size=int(args.cht_batch_size),
                small_implementation=cfg.cht.architecture,
                large_implementation=cfg.cht.architecture,
    
                small_cellprob_threshold=float(cht_high_threshold),
                large_cellprob_threshold=float(large_thr),
                nd2_chan=args.cht_nd2_chan,
                nd2_rgb_index=args.nd2_rgb_index,                
            )
        else:
            run_unet(
                model_path=retrained_cht_model_path,
                root_dir=inf_dir / "full_img_split" / "validation",
                output_path=inf_dir,
                aug_type=cfg.cht.aug_type,
                rgb_to_grey=cfg.cht.rgb_to_grey,
                batch_size=int(args.cht_batch_size),
                mask_type="tail",
                implementation=cfg.cht.architecture,
                save_prob_maps=False,
                cellprob_threshold=float(cht_high_threshold),
                nd2_chan=args.cht_nd2_chan,
                nd2_rgb_index=args.nd2_rgb_index,
            )
        return 0

    comp_area = None
    p95_area = None
    patch_height_local = patch_height
    cht_final_dim_local = None ## refinds max cht_final_dim because this does not control model dim
    gpu_mode = getattr(args, "cht_gpu_mode", "auto")
    if gpu_mode == "cpu":
        gpu_enabled = False
    elif gpu_mode == "gpu":
        gpu_enabled = True
    else:
        gpu_enabled = "auto"
        
    roi_meta_frames = []
    for t in ("train", "test", "validation"):
        if t == "train" and cfg.hspc.checkpoint_path is not None and med_cell_area is not None:
            resize_output = resize_patch_height_by_cell(
                train_dir=inf_dir / "full_img_split" / t,
                original_ph=int(patch_height),
                original_cell_area=float(med_cell_area),
                min_ph=patch_height, ## we cannot get smaller rois than ours lol
                max_ph=None,
                comp_area=None,
            )
            if isinstance(resize_output, int):
                patch_height_local = int(resize_output)
            elif isinstance(resize_output, (tuple, list)) and len(resize_output) == 3:
                patch_height_local, comp_area, p95_area = resize_output
                patch_height_local = int(patch_height_local)
            else:
                raise ValueError(f"Unexpected resize output: {resize_output!r}")
    
        print(f"PH cfg:{patch_height} now:{patch_height_local}")
        patch_height_local, cht_final_dim_local, roi_meta_df = dir_image_proc_cht(
            root_dir=inf_dir / "full_img_split" / t,
            cht_train_dir=inf_dir / "crop_and_rotated" / t,
            patch_dir=inf_dir / "patches" / t,
            patch_height=patch_height_local,
            cht_final_dim=cht_final_dim_local,
            preprocessing_backend=getattr(args, "cht_preprocessing_backend", "legacy"),            
            print_img=False,
            rotation_marigin=None,
            aug_type=cfg.hspc.aug_type,
            cht_rgb_to_grey=cfg.cht.rgb_to_grey,
            rgb_to_grey=cfg.hspc.rgb_to_grey,
            nd2_rgb_index = args.nd2_rgb_index,
            cht_nd2_chan = args.cht_nd2_chan,
            hspc_nd2_chan = args.hspc_nd2_chan,
            gpu_enabled=gpu_enabled,
            cht_worker_count=getattr(args, "cht_worker_count", 1),            
            write_crop_and_rotated=bool(getattr(args, "write_crop_and_rotated", False)),            
        )

        if roi_meta_df is not None and len(roi_meta_df) > 0:
            roi_meta_frames.append(roi_meta_df)
    print("Now retraining HSPC image directory")  
        
    ## model must run on original dimensions
    if patch_height is not None and patch_height_local is not None and patch_height_local != patch_height:
        hspc_post_proc_rescale = int(patch_height)
    else:
        hspc_post_proc_rescale = None
      
    retrained_hspc_model_path  = train_unet(root_dir = inf_dir / "patches",
                                                model_path = model_dir,
                                                output_path = inf_dir,
                                                aug_type=cfg.hspc.aug_type,
                                                rgb_to_grey=cfg.hspc.rgb_to_grey,
                                                train_aug_multiply = args.hspc_train_aug_multiply,
                                                batch_size = args.hspc_batch_size,
                                                learning_rate = args.hspc_lr,
                                                epochs = 100,
                                                fract_cell_threshold=0.7,
                                                needs_interpol = False,
                                                mask_type = "hspc",
                                                implementation = args.hspc_model_architecture,
                                                weighted_BCEWithLogitsLoss = True,
                                                starting_model = hspc_model_path,
                                                number_non_improve = args.hspc_number_non_improve,
                                                post_proc_rescale = hspc_post_proc_rescale,
                                                nd2_chan = args.hspc_nd2_chan,
                                                nd2_rgb_index = args.nd2_rgb_index
                                                )
                                                
    ## finding appropiate cell areas to use in next analysis!!                                        
    if hspc_model_path is None:  # only load if we didn't already
        retrained_hspc_json_path = str(retrained_hspc_model_path).replace("_ckpt.pth", ".json")
        with open(retrained_hspc_json_path, "r") as f:
            hspc_json_dict = json.load(f)
            ninety_five_perc_area = hspc_json_dict["ninety_five_perc_area"]
            med_cell_area = hspc_json_dict["med_cell_area"]

    ## -- cell areas to use ---
    use_cell_med = comp_area if comp_area is not None else med_cell_area
    use_cell_p95 = p95_area if p95_area is not None else ninety_five_perc_area

    ## finding best HSPC threshold by IOU 0.5 F1                                        
    hspc_high_threshold = test_unet(model_path=retrained_hspc_model_path,
                                        root_dir=inf_dir / "patches",  
                                        output_path=inf_dir,
                                        aug_type=cfg.hspc.aug_type,
                                        rgb_to_grey=cfg.hspc.rgb_to_grey, 
                                        batch_size=args.hspc_batch_size,
                                        fract_cell_threshold=0.7,
                                        med_cell_area=use_cell_med, 
                                        ninety_five_perc_area=use_cell_p95, 
                                        needs_interpol=False,
                                        mask_type="hspc",
                                        weighted_BCEWithLogitsLoss=True, 
                                        implementation=args.hspc_model_architecture,
                                        save_prob_maps=True, 
                                        cellprob_thresholds=np.arange(0.2, 1.00, 0.05).round(2).tolist(),
                                        validation=False,
                                        nd2_chan = args.hspc_nd2_chan,
                                        nd2_rgb_index = args.nd2_rgb_index,
                                        post_proc_rescale=hspc_post_proc_rescale
                                        )        
    
    ## Now validating this new model  
    print("Running full-image validation")
    run_unet(model_path = retrained_hspc_model_path,
                  root_dir = inf_dir / "patches" / "validation",
                  output_path = inf_dir,
                  aug_type = cfg.hspc.aug_type,
                  rgb_to_grey = cfg.hspc.rgb_to_grey,
                  batch_size = args.hspc_batch_size,
                  med_cell_area=use_cell_med, 
                  ninety_five_perc_area=use_cell_p95, 
                  fract_cell_threshold = 0.7,
                  mask_type = "hspc",
                  implementation = args.hspc_model_architecture,
                  save_prob_maps = True, ## _probs.npy used in assembling
                  post_proc_rescale = hspc_post_proc_rescale,
                  nd2_chan = args.hspc_nd2_chan,
                  nd2_rgb_index = args.nd2_rgb_index,
                  )
                  
    cht_dim_for_assembly = int(cht_final_dim_local if cht_final_dim_local is not None else cht_final_dim_max)
    val_roi_meta = None
    if roi_meta_frames:
        all_roi_meta = pd.concat(roi_meta_frames, ignore_index=True)
        val_roi_meta = all_roi_meta[all_roi_meta.get("root_name").notna()].copy()
    validation_met_path = assemble_probs_per_dir(image_dir =inf_dir / "crop_and_rotated" / "validation", 
                                                             patch_dir =  inf_dir / "patches" / "validation", 
                                                             cht_final_dim = cht_dim_for_assembly,                           
                                                             validation = True,
                                                             cellprob_thresholds = [hspc_high_threshold], ## using best threshold found in test data
                                                             med_cell_area = use_cell_med,
                                                             rgb_to_grey = cfg.hspc.rgb_to_grey,
                                                             aug_type = cfg.hspc.aug_type,
                                                             ninety_five_perc_area = use_cell_p95,
                                                             roi_meta_df=val_roi_meta,
                                                           )

    ## infer extension used for "full img" listing
    cht_ext = ".nd2" if args.cht_nd2_chan is not None else ".png"

     ## train_dim values: prefer reading from the newly produced jsons
    def _read_train_dim_from_model_json(ckpt_path: Path) -> int:
        meta_p = Path(str(ckpt_path).replace("_ckpt.pth", ".json"))
        with meta_p.open("r") as f:
            d = json.load(f)
        td = d.get("train_dim")
        if td is None:
            raise KeyError(f"{meta_p} missing 'train_dim'")
        return int(td)
    
    cht_train_dim = _read_train_dim_from_model_json(Path(retrained_cht_model_path))
    hspc_train_dim = _read_train_dim_from_model_json(Path(retrained_hspc_model_path))
    
    large_cht_train_dim = None
    large_used = retrained_large_cht_model_path is not None
    if large_used:
        large_cht_train_dim = _read_train_dim_from_model_json(Path(retrained_large_cht_model_path))
    
    # starting checkpoint paths used for initialization (from cfg)
    cht_start_ckpt = cfg.cht.checkpoint_path
    hspc_start_ckpt = cfg.hspc.checkpoint_path
    cht_large_start_ckpt = cfg.cht_large.checkpoint_path if cfg.cht_large else None
    
    now = datetime.now()
    global_dict = {
        "date": now.strftime("%m_%d_%Y"),
        "time": now.strftime("%H:%M:%S"),
        "mach_date_time": now.isoformat(timespec="seconds"),
        "user": getpass.getuser(),
    
        "img_dir": str(img_dir),
        "inf_dir": str(inf_dir),
    
        "train_size": count_imgs(inf_dir / "full_img_split" / "train", ext=cht_ext),
        "test_size": count_imgs(inf_dir / "full_img_split" / "test", ext=cht_ext),
        "validation_size": count_imgs(inf_dir / "full_img_split" / "validation", ext=cht_ext),
    
        "train_full_imgs": list_images(inf_dir / "full_img_split" / "train", extensions=(cht_ext,)),
        "test_full_imgs": list_images(inf_dir / "full_img_split" / "test", extensions=(cht_ext,)),
        "validation_full_imgs": list_images(inf_dir / "full_img_split" / "validation", extensions=(cht_ext,)),
    
        # geometry actually used
        "cht_final_dim": int(cht_dim_for_assembly),
        "patch_height": int(patch_height_local),
        "cutoff": (int(cutoff) if cutoff is not None else None),
    
        # hspc post-proc parameters actually used
        "med_cell_area": (float(use_cell_med) if use_cell_med is not None else None),
        "ninety_five_perc_area": (float(use_cell_p95) if use_cell_p95 is not None else None),
    
        "validation_ap_metrics_csv": str(validation_met_path) if validation_met_path is not None else None,
    
        "cht_model": {
            "train_dim": int(cht_train_dim),
            "image_type": args.cht_starting_model,  # keep user-selected label
            "architecture": cfg.cht.architecture,
            "aug_type": cfg.cht.aug_type,
            "rgb_to_grey": cfg.cht.rgb_to_grey,
    
            # training knobs
            "learning_rate": float(args.cht_lr),
            "batch_size": int(args.cht_batch_size),
            "train_aug_multiply": int(args.cht_train_aug_multiply),
            "number_non_improve": int(args.cht_number_non_improve),
    
            # results
            "cellprob_threshold": float(cht_high_threshold),
            "starting_model": str(cht_start_ckpt) if cht_start_ckpt is not None else None,
            "checkpoint_path": str(retrained_cht_model_path),
            "json_path": str(retrained_cht_model_path).replace("_ckpt.pth", ".json"),
        },
    
        "cht_model_large": {
            "used": bool(large_used),
            "train_dim": (int(large_cht_train_dim) if large_cht_train_dim is not None else None),
            "image_type": args.cht_starting_model,  # same label
            "architecture": (cfg.cht_large.architecture if cfg.cht_large else cfg.cht.architecture),
            "aug_type": (cfg.cht_large.aug_type if cfg.cht_large else cfg.cht.aug_type),
            "rgb_to_grey": (cfg.cht_large.rgb_to_grey if cfg.cht_large else cfg.cht.rgb_to_grey),
    
            # training knobs (same args)
            "learning_rate": float(args.cht_lr),
            "batch_size": int(args.cht_batch_size),
            "train_aug_multiply": int(args.cht_train_aug_multiply),
            "number_non_improve": int(args.cht_number_non_improve),
    
            # results (None if not used)
            "cellprob_threshold": (float(large_cht_high_threshold) if large_cht_high_threshold is not None else None),
            "starting_model": str(cht_large_start_ckpt) if cht_large_start_ckpt is not None else None,
            "checkpoint_path": (str(retrained_large_cht_model_path) if large_used else None),
            "json_path": (str(retrained_large_cht_model_path).replace("_ckpt.pth", ".json") if large_used else None),
        },
    
        "hspc_model": {
            "train_dim": int(hspc_train_dim),
            "image_type": args.hspc_starting_model,
            "architecture": cfg.hspc.architecture,
            "aug_type": cfg.hspc.aug_type,
            "rgb_to_grey": cfg.hspc.rgb_to_grey,
    
            # training knobs
            "learning_rate": float(args.hspc_lr),
            "batch_size": int(args.hspc_batch_size),
            "train_aug_multiply": int(args.hspc_train_aug_multiply),
            "number_non_improve": int(args.hspc_number_non_improve),
    
            # results
            "cellprob_threshold": float(hspc_high_threshold),
            "starting_model": str(hspc_start_ckpt) if hspc_start_ckpt is not None else None,
            "checkpoint_path": str(retrained_hspc_model_path),
            "json_path": str(retrained_hspc_model_path).replace("_ckpt.pth", ".json"),
        },
    }
    
    mdy = now.strftime("%m_%d_%Y")
    out_json = inf_dir / f"train_zebrafish_counter_{mdy}.json"
    with out_json.open("w") as f:
        json.dump(global_dict, f, indent=2)
    
    print(f"Metadata saved to {out_json}:\n this .json is what is provided to run_unet")
