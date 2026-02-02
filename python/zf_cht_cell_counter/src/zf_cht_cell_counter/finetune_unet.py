import argparse
from pathlib import Path
import subprocess
import os 
from textwrap import dedent
from typing import Iterable, Union, List, Literal
import getpass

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
    extensions: Iterable[str] = (".png",),
    mask_suffixes: Iterable[str] = ("_mask", "_cellseg", "_full"),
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

def build_parser():
    parser = argparse.ArgumentParser(description='Finetuning a pre-trained model to quantify the number of HSPCs in a given CHT image by providing ground truth labels')
    parser.add_argument('--img_dir', metavar='image_directory', type=str, default=".",
                        help='Image directory: All images in this directory will be evaluated')
    parser.add_argument('--inf_dir', metavar='inference_directory', type=str, default=(Path.cwd() / "inference"),
                        help='''Inference directory: All images will be coppied to here that have HSPC(_seg.npy) and CHT(_mask.png) annotations
                                - cell counts will be found at this directory''')
    parser.add_argument('--model_dir', metavar='model_directory', type=str, default=Path.cwd() / "models",
                        help='''Model directory: Where state-path of fine-tuned model will be saved alongside the associated .json for each model
                                - If you are looking to reuse this model, the paths of these models will need to reflect this .json
                                - Please use a model directory where models can stay permenantly if planning to reuse''')
    parser.add_argument('--cht_starting_model', metavar='cht_image_type', type=str, default="keyence",  # nargs='+',
                        help="""Currently supported CHT foundational models by training images:
                                "keyence": Runx-mCherry images (640x480) from Blaser lab microscope
                                  - denser HSPCs in CHT region / consistent orientation
                                "chem_screen": Runx-mCherry 1806 × 1753 pixels (+-449 × 454) images from chemical screening laboratory
                                  - much more spaced out with large areas of black space 
                                "none": no foundational model
                                  - training chosen implementation on CHT images w/o pre-trained weights""")
    parser.add_argument('--hspc_starting_model', metavar='image_type', type=str, default="keyence",  # nargs='+',
                        help="""Currently supported HSPC foundational models by training images:
                                "keyence": Runx-mCherry images (640x480) from Blaser lab microscope
                                  - denser HSPCs in CHT region / consistent orientation
                                "chem_screen": Runx-mCherry 1806 × 1753 pixels (+-449 × 454) images from chemical screening laboratory
                                  - much more spaced out with large areas of black space
                                "combined": trained on both image sets - robust default
                                "none": no foundational model
                                  - training chosen implementation on HSPC images w/o pre-trained weights""")
    parser.add_argument('--mode', metavar='mode', type=str, default="full",
                        help="""Running mode. Valid values:
                                - tail: outputs just predicted CHT (img_mask.png) for each region                             
                                - full: outputs predicted CHT, and directory with HSPCs imgs, and csv of HSPC counts
                                """)   
    parser.add_argument('--cht_lr', metavar='cht_learning_rate', type=float, default=5e-5,
                        help='how quickly CHT model learns during retraining -- default 5e-5')
    parser.add_argument('--hspc_lr', metavar='hspc_learning_rate', type=float, default=5e-5,
                        help='how quickly HSPC model learns during retraining -- default 5e-5')
    parser.add_argument('--cht_number_non_improve', metavar='cht_non_improving_epochs_allowed', type=int, default=10,
                        help='Number of epochs that CHT training loop will run with no improvement in test image loss value')
    parser.add_argument('--hspc_number_non_improve', metavar='hspc_non_improving_epochs_allowed', type=int, default=20,
                        help='Number of epochs that HSPC training loop will run with no improvement in test image loss value')
    parser.add_argument('--cht_train_aug_multiply', metavar='# of augmentations per cht training image', type=int, default=5,
                        help='Number of augmented images generated per CHT training full fish image -- default 5')
    parser.add_argument('--hspc_train_aug_multiply', metavar='# of augmentations per hspc training image', type=int, default=3,
                        help='Number of augmented images generated per HSPC training tile patch -- default 3')
    parser.add_argument('--cht_batch_size', metavar='batch_size_cht_model', type=int, default=8,
                        help='Batch size used for CHT predictions - Larger batch sizes increase speed but need greater GPU availability')
    parser.add_argument('--hspc_batch_size', metavar='batch_size_hspc_model', type=int, default=16,
                        help='Batch size used for predictions - Larger batch sizes increase speed but need greater GPU availability\n HSPC images will be smaller so can benefit from faster, higher batchsize')
    parser.add_argument('--perc_test', metavar='percentage_test_imgs', type=float, default=0.1,
                        help='percentage of images used for in-training testing')
    parser.add_argument('--perc_val', metavar='percentage_validation_imgs', type=float, default=0.1,
                        help='hpercentage of images used for post-training validation')
    parser.add_argument('--cht_aug_type', choices=['original','normalize_original','just_rotation','normalize_rotation','flip_rotate','original_hspcs'],
        default='original',
        help=dedent("""\
            CHT Augmentations:
              just_rotation: ±30° rot
              normalize_rotation: ±30° rot + normalize
              normalize_original: H/V flips + normalize
              original: H/V flips
              flip_rotate: H/V flips + ±45° rot + blur
              original_hspcs: 50% vflip
            (Color, brightness, and intensity jitter always on)
        """)
    )
    parser.add_argument('--hspc_aug_type', choices=['original', 'hspcs', 'normalize_original','just_rotation','normalize_rotation','flip_rotate','original_hspcs', "normalize_hspcs"],
        default='original',
        help=dedent("""\
            HSPC Augmentations:
              just_rotation: ±30° rot
              normalize_rotation: ±30° rot + normalize
              normalize_original: H/V flips + normalize
              original: H/V flips
              flip_rotate: H/V flips + ±45° rot + blur
              original_hspcs: 50% vflip
            (Color, brightness, and intensity jitter always on)
        """)
    )
    parser.add_argument(
        '--rgb_to_grey',
        choices=['rgb', 'none','stdgreyconv', 'learn_grey', 'auto', 'pick_red', 'pick_green', 'pick_blue'],
        default='stdgreyconv',
        help='Color handling: rgb=3ch; stdgreyconv=fixed 0.299/0.587/0.114; learn_grey=1x1 conv.'
    )
    parser.add_argument('--cht_rgb_to_grey',  choices=['rgb', 'none','stdgreyconv', 'learn_grey', 'auto', 'pick_red', 'pick_green', 'pick_blue'],
                        help='Override CHT color handling; falls back to --rgb_to_grey.')
    parser.add_argument('--hspc_rgb_to_grey', choices=['rgb', 'none','stdgreyconv', 'learn_grey', 'auto', 'pick_red', 'pick_green', 'pick_blue'],
                        help='Override HSPC color handling; falls back to --rgb_to_grey.')
    parser.add_argument('--cht_model_architecture', metavar='cht_implementation', type=str, default="Unet",
                        help="""Chosen model archetecture -- default U-Net
                              - 'Unet'       : "vanilla" U-Net. Strong default
                              - 'attention'  : Attention U-Net. Focuses skip connections on CHT areas; use if CHT/hspcs 
                                              found consistently in particular areas of cells
                              - 'r2unet'     : Recurrent Residual U-Net. Reportably better for low-contrast ROIs, 
                                              but has not performed well on benchmarked images
                              - 'small_unet' : lightweight U-Net. For limited VRAM or fast inference on large tiles; best for
                                              screening, with small trade-off in fine detail recall""")      
    parser.add_argument('--hspc_model_architecture', metavar='hpsc_implementation', type=str, default="Unet",
                        help="""Chosen model archetecture -- default U-Net
                              - 'Unet'       : "vanilla" U-Net. Strong default
                              - 'attention'  : Attention U-Net. Focuses skip connections on CHT areas; use if CHT/hspcs 
                                              found consistently in particular areas of cells
                              - 'r2unet'     : Recurrent Residual U-Net. Reportably better for low-contrast ROIs, 
                                              but has not performed well on benchmarked images
                              - 'small_unet' : lightweight U-Net. For limited VRAM or fast inference on large tiles; best for
                                              screening, with small trade-off in fine detail recall""")                      
    parser.add_argument("--cutoff", type=int, default=None, help='Pixel size cutoff for routing images to small vs large CHT model.')
    parser.add_argument(
        "--cht_nd2_chan",
        default=None,
        choices=["R", "G", "B", "GREY"],
        help=(
            "Color used for the CHT tissue when loading .nd2 files. "
            "R/G/B: map a single ND2 channel into that RGB slot (dataset decides which ND2 channel index). "
            "GREY: collapse ND2 to grayscale (then typically replicated to 3 channels for the model)."
        ),
    )
    parser.add_argument(
        "--hspc_nd2_chan",
        default=None,
        choices=["R", "G", "B", "GREY"],
        help=(
            "Color used for the HSPCells when loading .nd2 files. "
            "R/G/B: map a single ND2 channel into that RGB slot (dataset decides which ND2 channel index). "
            "GREY: collapse ND2 to grayscale (then typically replicated to 3 channels for the model)."
        ),
    )
    parser.add_argument(
        "--nd2_rgb_index",
        dest="nd2_rgb_index",
        default="GR",
        type=str,
        help=(
            "Mapping from ND2 channel order -> RGB slots. "
            "String length should match the number of ND2 channels in the file. "
            "Default: 'GR' means ND2 ch0->Green, ch1->Red. "
        ),
    )                        
    return parser                
## may just have people install the app for labelme https://labelme.io/docs/install-labelme-app

labelme_instructions = dedent("""
    Steps for labelme
    1) If the program is not already opened to --img_dir, open this directory 
    2) Click "Create Polygons" Icon and outline the CHT region by creating connecting points
    3) Click "Save" Icon - (object label: tail, ID#: 1)
    4) Click "Open" Icon in top left corner, and open another .png image and repeat proccess
    
    **Do NOT close labelme until you are done making CHT segmentations, as the script will now move 
    to cell segmenations
""")

def _max_dim(x):
    if x is None: 
        return None
    if isinstance(x, dict):
        return int(max(x.values()))
    return int(x)

  ## command line interface executed code 
def cli(args):
  
    import numpy as np
    import copy 
    import sys 
    import shutil
    import getpass
    from typing import Iterable, Union, List
    from datetime import datetime
    import json

    ## loading in all functions to complete pipeline
    from . import a01_img_mask_preproc as prp
    from . import a03_cht_patch_proc as cht_proc
    from . import a06_deployed_loops as unf
    from . import a04_utils as utils
    from . import interactive_cli as int_cli
    from . import model_setup
    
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
    cfg = model_setup.load_pipeline_cfg(args)
    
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

    utils.copy_new_dir(img_dir, inf_dir, needed_exts = needed_exts)
    
    print("First: Training for the CHT region")
    prp.png_train_test_part(Path(inf_dir),
                            Path(inf_dir) / "full_img_split",
                            perc_test = args.perc_test,
                            perc_val = args.perc_val,
                            max_dim = cutoff,
                            nd2_chan = args.cht_nd2_chan)
                            
    retrained_cht_model_path = unf.train_unet(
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
    cht_high_threshold = unf.test_unet(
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
        prp.png_train_test_part(Path(inf_dir) / "full_img_split" / "large_imgs",
                                Path(inf_dir) / "full_img_split" / "large_img_split",
                                perc_test = args.perc_test,
                                perc_val = args.perc_val,
                                max_dim = None)
                                
        retrained_large_cht_model_path=unf.train_unet(root_dir = Path(inf_dir) / "full_img_split" / "large_img_split",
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
        large_cht_high_threshold = unf.test_unet(model_path = retrained_large_cht_model_path,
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
            )
        else:
            unf.run_unet(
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

    cht_final_dim_local = None
    if args.hspc_nd2_chan is not None:
        poss_cht = 0
        for t in ("train", "test", "validation"):
            cht_dim = utils.export_nd2_channel_mips(inf_dir / "full_img_split" / t, nd2_rgb_index=args.nd2_rgb_index)
            poss_cht = max(poss_cht, int(cht_dim))
        cht_final_dim_local = int(poss_cht)
    
    comp_area = None
    p95_area = None
    patch_height_local = patch_height
    
    for t in ("train", "test", "validation"):
        if t == "train" and cfg.hspc.checkpoint_path is not None and med_cell_area is not None:
            resize_output = utils.resize_patch_height_by_cell(
                train_dir=inf_dir / "full_img_split" / t,
                original_ph=int(patch_height),
                original_cell_area=float(med_cell_area),
                min_ph=int(patch_height),
                max_ph=int(cht_final_dim_local if cht_final_dim_local is not None else cht_final_dim_max),
                comp_area=None,
            )
            if isinstance(resize_output, int):
                patch_height_local = int(resize_output)
            elif isinstance(resize_output, (tuple, list)) and len(resize_output) == 3:
                patch_height_local, comp_area, p95_area = resize_output
                patch_height_local = int(patch_height_local)
            else:
                raise ValueError(f"Unexpected resize output: {resize_output!r}")
    
        use_cht_dim = int(cht_final_dim_local if cht_final_dim_local is not None else cht_final_dim_max)
    
        print(f"PH cfg:{patch_height} now:{patch_height_local}, cht_final_dim={use_cht_dim}")
    
        patch_height_local, cht_final_dim_local, _ = cht_proc.dir_image_proc_cht(
            root_dir=inf_dir / "full_img_split" / t,
            cht_train_dir=inf_dir / "crop_and_rotated" / t,
            patch_dir=inf_dir / "patches" / t,
            patch_height=int(patch_height_local),
            cht_final_dim=int(use_cht_dim),
            print_img=False,
            rotation_marigin=None,
        )
        print("Now retraining HSPC image directory")  
    
    ## model must run on original dimensions
    if patch_height is not None and patch_height_local is not None and patch_height_local != patch_height:
        hspc_post_proc_rescale = int(patch_height)
    else:
        hspc_post_proc_rescale = None
      
    retrained_hspc_model_path  = unf.train_unet(root_dir = inf_dir / "patches",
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
                                                nd2_rgb_index = None)
                                                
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
    hspc_high_threshold = unf.test_unet(model_path=retrained_hspc_model_path,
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
    unf.run_unet(model_path = retrained_hspc_model_path,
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
                  post_proc_rescale = hspc_post_proc_rescale)
                  
    cht_dim_for_assembly = int(cht_final_dim_local if cht_final_dim_local is not None else cht_final_dim_max)
    validation_met_path = cht_proc.assemble_probs_per_dir( image_dir =  inf_dir / "crop_and_rotated" / "validation", 
                                                           patch_dir =  inf_dir / "patches" / "validation", 
                                                           cht_final_dim = cht_dim_for_assembly,                           
                                                           validation = True,
                                                           cellprob_thresholds = [hspc_high_threshold], ## using best threshold found in test data
                                                           med_cell_area = use_cell_med,
                                                           rgb_to_grey = cfg.hspc.rgb_to_grey,
                                                           aug_type = cfg.hspc.aug_type,
                                                           ninety_five_perc_area = use_cell_p95)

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

def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

## so .py scripts can still be run
if __name__ == "__main__":
    raise SystemExit(main())
