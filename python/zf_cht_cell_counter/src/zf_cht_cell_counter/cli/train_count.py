import argparse
from pathlib import Path
from textwrap import dedent
from typing import Iterable, Union, List

from zf_cht_cell_counter.pipelines.training_pipeline import cli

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

def build_parser():
    parser = argparse.ArgumentParser(description='Finetuning a pre-trained model to quantify the number of HSPCs in a given CHT image by providing ground truth labels')
    parser.add_argument('--img_dir', metavar='image_directory', type=str, default=".",
                        help='Image directory: All images in this directory will be evaluated')
    parser.add_argument('--inf_dir', metavar='inference_directory', type=str, default=(Path.cwd() / "inference"),
                        help='''Inference directory: All images will be coppied to here that have HSPC(_seg.npy) and CHT(_mask.png/_mask.npy) annotations
                                - cell counts will be found at this directory''')
    parser.add_argument('--patch_output_mode', type=str, choices=["png", "npy"], default="png",
                        help='Patch output format used during CHT->HSPC preprocessing.')
    parser.add_argument('--write_crop_and_rotated', action='store_true', default=False,
                        help='Write crop_and_rotated intermediate files (default: off).')   
    parser.add_argument(
        '--cht_preprocessing_backend',
        type=str,
        choices=["legacy", "cv2_roi_local"],
        default="legacy",
        help=(
            'CHT crop/rotate/patch preprocessing backend. legacy uses the original '
            'scikit-image full-image rotation path; cv2_roi_local uses the OpenCV '
            'ROI-local affine path from cht_roi_local.py.'
        ),
    )                        
    parser.add_argument(
        '--no_patch_write_files',
        action='store_false',
        dest='patch_write_files',
        help='Do not write patch artifacts to disk.',
    )
    parser.add_argument('--cht_gpu_mode', type=str, choices=["auto", "cpu", "gpu"], default="auto",
                        help='GPU usage mode for CHT full-image preprocessing.')
    parser.add_argument('--cht_worker_count', type=str, default="1",
                        help=('Worker count for per-image CHT localization/rotation preprocessing. '
                              'Use 1 for serial execution, an integer for CPU worker-pool execution, '
                              'or auto to use a small CPU pool while keeping explicit GPU mode serial.'))                        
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
    parser.add_argument('--cht_lr', metavar='cht_learning_rate', type=float, default=1e-4,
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
    parser.add_argument('--cht_aug_type', default='original',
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
    parser.add_argument('--hspc_aug_type', default='original',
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
                              - 'unet_plus_plus' : Nested U-Net with dense skip pathways                                              
                              - 'small_unet' : lightweight U-Net. For limited VRAM or fast inference on large tiles; best for
                                              screening, with small trade-off in fine detail recall""")      
    parser.add_argument('--hspc_model_architecture', metavar='hpsc_implementation', type=str, default="Unet",
                        help="""Chosen model archetecture -- default U-Net
                              - 'Unet'       : "vanilla" U-Net. Strong default
                              - 'attention'  : Attention U-Net. Focuses skip connections on CHT areas; use if CHT/hspcs 
                                              found consistently in particular areas of cells
                              - 'r2unet'     : Recurrent Residual U-Net. Reportably better for low-contrast ROIs, 
                                              but has not performed well on benchmarked images
                              - 'unet_plus_plus' : Nested U-Net with dense skip pathways                                              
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
            "GREY: collapse ND2 to grayscale"
        ),
    )
    parser.add_argument(
        "--hspc_nd2_chan",
        default=None,
        choices=["R", "G", "B", "GREY"],
        help=(
            "Color used for the HSPCells when loading .nd2 files. "
            "R/G/B: map a single ND2 channel into that RGB slot (dataset decides which ND2 channel index). "
            "GREY: collapse ND2 to grayscale"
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
    parser.add_argument(
        '--f1_inst_seg_type',
        type=str,
        choices=['fps', 'connected_comp'],
        default='fps',
        help='Instance-seg variant used for HSPC threshold F1 selection during training/testing.',
    )    
    return parser
  
## may just have people install the app for labelme https://labelme.io/docs/install-labelme-app
## NEED TO REVISIT BEFORE SUBMISSION
labelme_instructions = dedent("""
    Steps for labelme
    1) If the program is not already opened to --img_dir, open this directory 
    2) Click "Create Polygons" Icon and outline the CHT region by creating connecting points
    3) Click "Save" Icon - (object label: tail, ID#: 1)
    4) Click "Open" Icon in top left corner, and open another .png image and repeat proccess
    
    **Do NOT close labelme until you are done making CHT segmentations, as the script will now move 
    to cell segmenations
""")

def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return cli(args)

## so .py scripts can still be run
if __name__ == "__main__":
    raise SystemExit(main())
