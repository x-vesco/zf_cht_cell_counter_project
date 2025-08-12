import argparse
from pathlib import Path
import subprocess
import os 
from textwrap import dedent
parser = argparse.ArgumentParser(description='Run a pre-trained model to quantify the number of HSPCs in a given CHT image')
parser.add_argument('--img_dir', metavar='image_directory', type=str, default=Path.cwd(),
                    help='Image directory: All images in this directory will be evaluated')
parser.add_argument('--img_type', metavar='image_type', type=str, default="keyence",  # nargs='+',
                    help="""Currently supported trained models by training images:
                            "keyence": Runx-mCherry images (640x480) from Blaser lab microscope
                              - denser HSPCs in CHT region / consistent orientation
                            "chem_screen": Runx-mCherry 1806 × 1753 pixels (+-449 × 454) images from chemical screening laboratory
                              - much more spaced out with large areas of black space
                            "combined": trained on both of these directories
                              - best to use if unsure on fit but is much worse especially at predicting CHT region""")
parser.add_argument('--mode', metavar='mode', type=str, default="full",
                    help="""Running mode. Valid values:
                            - tail: outputs just predicted CHT (img_mask.png) for each region                             
                            - full: outputs predicted CHT, and directory with HSPCs imgs, and csv of HSPC counts
                            """)                                  
parser.add_argument('--inf_dir', metavar='inference_directory', type=str, default=(Path.cwd() / "inference"),
                    help='''Inference directory: All images will be coppied to here, with CHT and HSPC infernence
                          -cell-counts will be found at this directory''')
parser.add_argument('--batch_size', metavar='batch_size', type=int, default=16,
                    help='Batch size used for predictions - Larger batch sizes increase speed but need greater GPU availability')

args = parser.parse_args()

img_dir = Path(args.img_dir).expanduser().resolve()

if not img_dir.exists() or not img_dir.is_dir():
    raise FileNotFoundError(f"The provided path '{img_dir}' is not a valid directory.")

def _pyqt5_plugins_dir() -> str | None:
    try:
        import PyQt5  # must be installed in the same env where you run this script
        return os.path.join(os.path.dirname(PyQt5.__file__), "Qt5", "plugins")
    except Exception:
        return None

## THIS WAS CREATED WITH THE HELP OF CHAT-GPT 5 THINKING
def open_labelme_blocking(target_dir: str | Path, autosave: bool = True) -> None:
    target_dir = str(Path(target_dir).expanduser().resolve())
    env = os.environ.copy()

    # Clean vars that commonly cause Qt mixing across OSes
    for var in ("QT_API", "QT_PLUGIN_PATH", "LD_LIBRARY_PATH"):
        env.pop(var, None)

    # Prefer the Qt plugins from the PyQt5 in THIS interpreter (safe for pip and conda)
    qt_plugins = _pyqt5_plugins_dir()
    if qt_plugins and os.path.isdir(qt_plugins):
        env["QT_PLUGIN_PATH"] = qt_plugins

    # Build the command in a PATH-independent way
    cmd = [sys.executable, "-m", "labelme", target_dir]
    if autosave:
        cmd += ["--autosave"]

    # Cross-platform display handling
    if sys.platform.startswith("linux"):
        disp = env.get("DISPLAY")
        # If no display (or a bogus :0), try xvfb; otherwise instruct the user
        if not disp or disp == ":0":
            raise RuntimeError(
                "No GUI display detected (DISPLAY unset) and xvfb-run not found.\n"
                "Install it (e.g., `sudo apt-get install -y xvfb`) or use X11 forwarding (ssh -X), "
                "or run on a desktop session."
            )
    # macOS & Windows: nothing special needed
    # BLOCKS here until Labelme is closed
    subprocess.run(cmd, env=env, check=True)

labelme_instructions = dedent("""
    Steps for labelme

    1) If the program is not already opened to --img_dir, open this directory 
    2) Click "Create Polygons" Icon and outline the CHT region by creating connecting points
    3) Click "Save" Icon - (object label: tail, ID#: 1)
    4) Click "Open" Icon in top left corner, and open another .png image and repeat proccess
    
    **Do NOT close labelme until you are done making CHT segmentations, as the script will now move 
    to cell segmenations
""")

    
if __name__ == "__main__":
    import numpy as np
    import copy 
    import sys 
    import shutil

    ## loading in all functions to complete pipeline
    import a03_cht_patch_proc as cht_proc
    import a06_deployed_loops as unf
    import a04_utils as utils
    
    model_root = '/workspace/ai_imaging_models/models'

    if args.img_type == "keyence":
        cht_model_path = "keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth"
        hspc_model_path = "stdgreyconv_original_08_06_2025_keyence_training_imgs_weight_hspc_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"   
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"        
        args.patch_height = 96
        args.cht_final_dim = 640
        args.med_cell_area = 9.239933101762512
        args.ninety_five_perc_area = 14.0
    elif args.img_type == "chem_screen":
        cht_model_path = "stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth"
        large_cht_model_path = "stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth"
        hspc_model_path = "stdgreyconv_original_08_05_2025_chem_screen_weight_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"   
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"        
        args.patch_height = 128
        args.cht_final_dim = 1286
        args.med_cell_area = 10.580242861831309
        args.ninety_five_perc_area = 18.0
    elif args.img_type == "combined":
        cht_model_path = 0
        hspc_model_path = 0
        args.aug_type = "original"
        args.rgb_to_grey = "stdgreyconv"
        args.patch_height = 0
        args.med_cell_area = 9.910088
        args.ninety_five_perc_area = 16.0        
    else:
        raise ValueError(f"Arguement --img_type is needed: currently {args.img_type}")
    
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)
    
    utils.copy_new_dir(img_dir, inf_dir)
    
    print('''LabelMe is now opening so you can create your own CHT region segmenations")
    Please segment the whole CHT region
    print("Using this app this will happen in a couple of steps")
    print("1. Click Create Polygons on the left-hand side")
    open_labelme_blocking(inf_dir)

    
    if args.img_type == "chem_screen":
        unf.run_split_cht_unet(root_dir = inf_dir, 
                              small_model_path = Path(model_root) / cht_model_path,
                              large_model_path = Path(model_root) / large_cht_model_path,
                              cutoff = 2048,
                              small_model_rgb_to_grey = args.cht_rgb_to_grey,
                              large_model_rgb_to_grey = args.cht_rgb_to_grey,
                              small_model_aug_type = args.cht_aug_type,
                              large_model_aug_type = args.cht_aug_type,
                              batch_size = 16,
                              small_implementation = "Unet", 
                              large_implementation = "Unet",
                              small_cellprob_threshold = 0.85,
                              large_cellprob_threshold = 0.8)
    else:    
        unf.run_unet(model_path = Path(model_root) / cht_model_path,
                    root_dir = inf_dir,
                    output_path = inf_dir,
                    aug_type = args.cht_aug_type,
                    rgb_to_grey= args.cht_rgb_to_grey,
                    batch_size = args.batch_size,
                    fract_cell_threshold = 0.7,
                    mask_type = "tail",
                    implementation = "Unet",
                    save_prob_maps = False, 
                    cellprob_threshold = 0.6)
              
    if args.mode == "full":           
        cht_proc.dir_image_proc_cht(root_dir=inf_dir,
                                    cht_train_dir=Path(inf_dir) / "crop_and_rotated",
                                    patch_dir=Path(inf_dir) / "patches",
                                    patch_height=args.patch_height,
                                    cht_final_dim=args.cht_final_dim,
                                    print_img=False,
                                    create_weight_maps=True,
                                    rotation_marigin=None)           
        ## creates _probs.npy 
        unf.run_unet(model_path = Path(model_root) / hspc_model_path,
                     root_dir = Path(inf_dir) / "patches",
                     output_path = inf_dir,
                     aug_type = args.hspc_aug_type,
                     rgb_to_grey=args.hspc_rgb_to_grey,
                     batch_size = args.batch_size,
                     fract_cell_threshold = 0.7,
                     mask_type = "hspc",
                     implementation = "Unet",
                     save_prob_maps = True)
                      
        cht_proc.assemble_probs_per_dir(image_dir = Path(inf_dir) / "crop_and_rotated", 
                                        patch_dir = Path(inf_dir) / "patches",
                                        cht_final_dim = args.cht_final_dim,
                                        validation = False,
                                        cellprob_thresholds = [0.5],
                                        med_cell_area = args.med_cell_area,
                                        ninety_five_perc_area = args.ninety_five_perc_area)
        
            
      
      

