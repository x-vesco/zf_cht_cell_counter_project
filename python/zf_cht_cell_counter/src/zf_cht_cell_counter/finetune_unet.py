import argparse
from pathlib import Path
import subprocess
import os 
from textwrap import dedent
from typing import Iterable, Union, List, Literal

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
    parser.add_argument('--cutoff', type=int, default=2048,
                        help='Pixel size cutoff for routing images to small vs large CHT model.')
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

    ## so deal with default values
    args.cht_rgb_to_grey  = args.cht_rgb_to_grey  or args.rgb_to_grey
    args.hspc_rgb_to_grey = args.hspc_rgb_to_grey or args.rgb_to_grey
    if args.cht_starting_model == "none":
        args.cht_starting_model = None
    if args.hspc_starting_model == "none":
        args.hspc_starting_model = None
    
    model_root = Path('/workspace/ai_imaging_models/models')
    
    hspc_model_name = None
    cht_model_name = None 
    large_cht_model_name = None

    if args.cht_starting_model == "keyence":
        cht_model_name = "keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth"
        large_cht_model_name = None        
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv" 
        args.cht_model_architecture = "Unet"
    elif args.cht_starting_model == "chem_screen":
        cht_model_name = "stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth"
        large_cht_model_name = "stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"
        args.cht_model_architecture = "Unet"
    elif args.cht_starting_model is None:
        cht_model_name = None ## all other variables are parsed 
        large_cht_model_name = None
    else:    
        raise ValueError(f"Arguement --cht_starting_model is needed: currently {args.cht_starting_model}")        
    
    if args.hspc_starting_model == "keyence":
        hspc_model_name = "stdgreyconv_original_08_06_2025_keyence_training_imgs_weight_hspc_ckpt.pth"
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv" 
        args.cht_model_architecture = "Unet"
        patch_height = int(96)
        cht_final_dim = int(640)
        med_cell_area = 9.239933101762512
        ninety_five_perc_area = 14.0
    elif args.hspc_starting_model == "chem_screen":
        hspc_model_name = "stdgreyconv_original_08_05_2025_chem_screen_weight_ckpt.pth"
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"
        args.hspc_model_architecture = "Unet"
        patch_height = int(128)
        cht_final_dim = int(1286)
        med_cell_area = 10.580242861831309
        ninety_five_perc_area = 18.0
    elif args.hspc_starting_model == "combined":
        hspc_model_name = "stdgreyconv_original_08_13_2025_comb_cs_stch_weight_hspc_ckpt.pth"
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"
        args.hspc_model_architecture = "Unet"        
        patch_height = int(128)
        cht_final_dim = None
        med_cell_area = 9.910088
        ninety_five_perc_area = 16.0   
    elif args.hspc_starting_model is None:
        hspc_model_name = None
        patch_height = None
        cht_final_dim = None
        med_cell_area = None
        ninety_five_perc_area = None   
    else:
        raise ValueError(f"Arguement --hspc_starting_model is needed: currently {args.hspc_starting_model}")
    
    img_dir = Path(args.img_dir).expanduser().resolve()
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir).expanduser().resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    ### allows us to get models from hugging face // finds repo after downloaded // then as last resort downloads
    hf_id = "x-vesco"  ## my hugging_face id 
    hf_repo = "zf_cell_counter" ## the repos name 

    cht_model_path = utils.get_model_path(cht_model_name, model_root, hf_id, hf_repo)
    large_cht_model_path = utils.get_model_path(large_cht_model_name, model_root, hf_id, hf_repo)
    hspc_model_path = utils.get_model_path(hspc_model_name, model_root, hf_id, hf_repo)

    ### THIS IS WHERE WE NEED TO OPEN LABELME
    ### NOW OPEN CELLPOSE GUI FOR SEG.NPY ANNOTATION
    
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
                            max_dim = args.cutoff,
                            nd2_chan = args.cht_nd2_chan)
                            
    retrained_cht_model_path=unf.train_unet(root_dir = inf_dir/ "full_img_split",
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
                                            starting_model = cht_model_path,
                                            number_non_improve = args.cht_number_non_improve,
                                            nd2_chan = args.cht_nd2_chan,
                                            nd2_rgb_index = args.nd2_rgb_index)
                                  
    print(f"New model state directory located at {retrained_cht_model_path}")                       
    ## test UNET and prints out and saves highest threshold for CHT model
    cht_high_threshold = unf.test_unet(model_path = retrained_cht_model_path,
                                      root_dir = inf_dir / "full_img_split",  
                                      output_path = inf_dir,
                                      aug_type = args.cht_aug_type,
                                      rgb_to_grey = args.cht_rgb_to_grey, 
                                      batch_size = args.cht_batch_size,
                                      fract_cell_threshold = 0.7,
                                      needs_interpol = False,
                                      mask_type = "tail",
                                      weighted_BCEWithLogitsLoss = True, 
                                      implementation = "Unet", 
                                      save_prob_maps = False, 
                                      cellprob_thresholds = np.arange(0.2, 1.00, 0.05).round(2).tolist(),
                                      validation = False,
                                      nd2_chan = args.cht_nd2_chan,
                                      nd2_rgb_index = args.nd2_rgb_index
                                      )
                                      
    if (Path(inf_dir) / "full_img_split" / "large_imgs").is_dir() and any((Path(inf_dir) / "full_img_split" / "large_imgs").glob("*.png")):
        if args.cht_nd2_chan is not None:
            raise ValueError("provided .nd2 paths, which currently do not support splitting into large image cht segmentation training")
        ## now fine-tune 2048 max model to focus on larger images 
        prp.png_train_test_part(Path(inf_dir) / "full_img_split" / "large_imgs",
                                Path(inf_dir) / "full_img_split" / "large_img_split",
                                perc_test = args.perc_test,
                                perc_val = args.perc_val,
                                max_dim = 4000)
                                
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
        if globals().get("retrained_large_cht_model_path") is not None:
            # choose which threshold to use for large model
            large_thr = float(globals().get("large_cht_high_threshold", cht_high_threshold))
    
            run_split_cht_unet(
                root_dir=inf_dir / "full_img_split" / "validation", 
                small_model_path=retrained_cht_model_path,
                large_model_path=retrained_large_cht_model_path,
                cutoff=int(args.cutoff),
    
                small_model_rgb_to_grey=args.cht_rgb_to_grey,
                large_model_rgb_to_grey=args.cht_rgb_to_grey,
                small_model_aug_type=args.cht_aug_type,
                large_model_aug_type=args.cht_aug_type,
    
                batch_size=int(args.cht_batch_size),
                small_implementation=args.cht_model_architecture,
                large_implementation=args.cht_model_architecture,
    
                small_cellprob_threshold=float(cht_high_threshold),
                large_cellprob_threshold=float(large_thr),
                )
        else:
            # No large model available -> just run the single model on everything
            unf.run_unet(
                model_path=retrained_cht_model_path,
                root_dir=inf_dir / "full_img_split" / "validation",
                output_path=inf_dir,
                aug_type=args.cht_aug_type,
                batch_size=args.cht_batch_size,
                mask_type="tail",
                implementation=args.cht_model_architecture,
                save_prob_maps=False,
                cellprob_threshold=float(cht_high_threshold),
                nd2_chan=args.cht_nd2_chan,
                nd2_rgb_index=args.nd2_rgb_index,
            )
        return 0

    if args.hspc_nd2_chan is not None:
        poss_cht = 0
        for t in ("train", "test", "validation"):
            cht_dim = utils.export_nd2_channel_mips(
                inf_dir / "full_img_split" / t, 
                nd2_rgb_index=args.nd2_rgb_index,
            )
            poss_cht = max(poss_cht, int(cht_dim))
    
        cht_final_dim = poss_cht
    
    comp_area = None
    p95_area = None
    original_ph = patch_height
    for t in ("train", "test", "validation"):
        if t == "train" and args.hspc_starting_model is not None: ## cannot run when no base comparision 
            resize_output =utils.resize_patch_height_by_cell(train_dir = inf_dir / "full_img_split" / t,
                                                 original_ph = original_ph,
                                                 original_cell_area = float(med_cell_area),
                                                 min_ph = int(patch_height),
                                                 max_ph = cht_final_dim,
                                                 comp_area = None)
            ## handling multiple outputs
            if isinstance(resize_output, int):
                patch_height = resize_output
            elif isinstance(resize_output, (tuple, list)):
                if len(resize_output) == 3:
                    patch_height, comp_area, p95_area = resize_output
                    print(f"New cell area values: median {comp_area}, 95th percentile {p95_area}")
            else:
                raise ValueError(
                    f"Resizing calc must return an int, or a tuple/list of length 1 or 3; "
                    f"got length {len(resize_output)}: {resize_output!r}"
                )
            
            ## making sure it is integer 
            if isinstance(patch_height, int):
                patch_height = patch_height
            else: 
                raise ValueError(f"Output from resizing calc for new patch height must be integer")
                
        print(f"PH: original:{original_ph} now:{patch_height}, cht_final_dim={cht_final_dim}")
        patch_height, cht_final_dim, _ = cht_proc.dir_image_proc_cht(root_dir= inf_dir / "full_img_split" / t,
                                                                  cht_train_dir = inf_dir / "crop_and_rotated" / t,
                                                                  patch_dir =  inf_dir / "patches" / t,
                                                                  patch_height = patch_height,
                                                                  cht_final_dim = cht_final_dim,
                                                                  print_img = False,
                                                                  rotation_marigin = None)   
                     
    print("Now retraining HSPC image directory")  
    
    ## model must run on original dimensions
    if original_ph != patch_height:
        hspc_post_proc_rescale = original_ph
    else:
        hspc_post_proc_rescale = None
      
    retrained_hspc_model_path  = unf.train_unet(root_dir = inf_dir / "patches",
                                                model_path = model_dir,
                                                output_path = inf_dir,
                                                aug_type=args.hspc_aug_type,
                                                rgb_to_grey=args.hspc_rgb_to_grey,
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
                                        aug_type=args.hspc_aug_type,
                                        rgb_to_grey=args.hspc_rgb_to_grey, 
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
                  aug_type = args.hspc_aug_type,
                  rgb_to_grey=args.hspc_rgb_to_grey,
                  batch_size = args.hspc_batch_size,
                  med_cell_area=use_cell_med, 
                  ninety_five_perc_area=use_cell_p95, 
                  fract_cell_threshold = 0.7,
                  mask_type = "hspc",
                  implementation = args.hspc_model_architecture,
                  save_prob_maps = True, ## _probs.npy used in assembling
                  post_proc_rescale = hspc_post_proc_rescale)
                  
    
    validation_met_path = cht_proc.assemble_probs_per_dir( image_dir =  inf_dir / "crop_and_rotated" / "validation", 
                                                           patch_dir =  inf_dir / "patches" / "validation", 
                                                           cht_final_dim = cht_final_dim,                           
                                                           validation = True,
                                                           cellprob_thresholds = [hspc_high_threshold], ## using best threshold found in test data
                                                           med_cell_area = use_cell_med,
                                                           rgb_to_grey = args.hspc_rgb_to_grey,
                                                           aug_type = args.hspc_aug_type,
                                                           ninety_five_perc_area = use_cell_p95)
    if args.cht_nd2_chan is not None:
        cht_ext = ".nd2"
    else:
        cht_ext = ".png"

    ## loading all variables for train_dims for each model
    retrained_cht_json_path = str(retrained_cht_model_path).replace("_ckpt.pth", ".json")
    
    with open(retrained_cht_json_path, "r") as f:
        retrained_cht_meta = json.load(f)
    cht_train_dim = int(retrained_cht_meta.get("train_dim")) 
      ## if we have a large cht model trained   
    large_cht_train_dim = None
    if globals().get("retrained_large_cht_model_path"):
        retrained_large_cht_json = str(retrained_large_cht_model_path).replace("_ckpt.pth", ".json")
        with open(retrained_large_cht_json, "r") as f:
            retrained_large_meta = json.load(f)
        large_cht_train_dim = int(retrained_large_meta.get("train_dim"))
      ## for hspc model
    retrained_hspc_json_path = str(retrained_hspc_model_path).replace("_ckpt.pth", ".json")
    with open(retrained_hspc_json_path, "r") as f:
        retrained_hspc_meta = json.load(f)
    hspc_train_dim = int(retrained_hspc_meta.get("train_dim"))

    global_dict = {
        "date":  datetime.now().strftime("%m_%d_%Y"),
        "time": datetime.now().strftime("%H:%M:%S"),
        "mach_date_time": datetime.now().isoformat(timespec="seconds"),
        "user": getpass.getuser(),
        "img_dir": str(img_dir),
        "inf_dir": str(inf_dir),
        "train_size": count_imgs(Path(inf_dir) / "full_img_split"/ "train", ext=cht_ext),
        "test_size": count_imgs(Path(inf_dir) / "full_img_split"/ "test", ext=cht_ext),
        "validation_size": count_imgs(Path(inf_dir) / "full_img_split"/ "validation", ext=cht_ext),
        "train_full_imgs": list_images(Path(inf_dir) / "full_img_split"/ "train", extensions = (cht_ext,)),
        "test_full_imgs": list_images(Path(inf_dir) / "full_img_split"/ "test", extensions = (cht_ext,)),
        "validation_full_imgs": list_images(Path(inf_dir) / "full_img_split"/ "validation", extensions = (cht_ext,)),
        "cht_final_dim": int(cht_final_dim),
        "patch_height": int(patch_height),
        "med_cell_area": float(use_cell_med),
        "cutoff": int(args.cutoff),
        "ninety_five_perc_area": float(use_cell_p95),
        "validation_ap_metrics_csv": validation_met_path,
        "cht_model": {
            "train_dim": cht_train_dim,
            "image_type": args.cht_starting_model,
            "architecture": getattr(args, "cht_model_architecture", "Unet"),
            "aug_type": getattr(args, "cht_aug_type", None),
            "rgb_to_grey": getattr(args, "cht_rgb_to_grey", None),
            "learning_rate": float(args.cht_lr),
            "batch_size": int(args.cht_batch_size),
            "train_aug_multiply": int(args.cht_train_aug_multiply),
            "number_non_improve": int(args.cht_number_non_improve),
            "cellprob_threshold": cht_high_threshold,
            "starting_model": str(cht_model_path) if cht_model_path is not None else None,
            "checkpoint_path": str(retrained_cht_model_path),
            "json_path": (str(retrained_cht_model_path)).replace("_ckpt.pth", ".json")
        }, 
        "cht_model_large": {
            "train_dim": large_cht_train_dim,
            "used": bool(globals().get("retrained_large_cht_model_path")),
            "starting_model": str(large_cht_model_path) if large_cht_model_path is not None else None,
            "architecture": getattr(args, "cht_model_architecture", "Unet"),
            "cellprob_threshold": (
                float(globals().get("large_cht_high_threshold"))
                if globals().get("large_cht_high_threshold") is not None else None),
            "checkpoint_path": (
                str(globals().get("retrained_large_cht_model_path"))
                if globals().get("retrained_large_cht_model_path") else None),
            "json_path": (
                str(globals().get("retrained_large_cht_model_path")).replace("_ckpt.pth", ".json")
                if globals().get("retrained_large_cht_model_path") else None)},
        "hspc_model": {
            "train_dim": hspc_train_dim,
            "cellprob_threshold": hspc_high_threshold,
            "image_type": args.hspc_starting_model,
            "architecture": getattr(args, "hspc_model_architecture", "Unet"),
            "aug_type": getattr(args, "hspc_aug_type", None),
            "rgb_to_grey": getattr(args, "hspc_rgb_to_grey", None),
            "learning_rate": float(args.hspc_lr),
            "batch_size": int(args.hspc_batch_size),
            "train_aug_multiply": int(args.hspc_train_aug_multiply),
            "number_non_improve": int(args.hspc_number_non_improve),
            "starting_model": str(hspc_model_path) if hspc_model_path is not None else None,
            "checkpoint_path": str(retrained_hspc_model_path),
            "json_path": (str(retrained_hspc_model_path)).replace("_ckpt.pth", ".json")
    }    
    }

    ## save JSON
    mdy = datetime.now().strftime("%m_%d_%Y")
    out_json = Path(inf_dir) / f"train_zebrafish_counter_{mdy}.json"
    with open(out_json, "w") as f:
        json.dump(global_dict, f, indent=2)
    print(f"Metadata saved to {out_json}:\n this .json is what is provided to run_unet")
    return 0

def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

## so .py scripts can still be run
if __name__ == "__main__":
    raise SystemExit(main())
