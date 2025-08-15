import argparse
from pathlib import Path
import subprocess
import os 
from textwrap import dedent

parser = argparse.ArgumentParser(description='Finetuning a pre-trained model to quantify the number of HSPCs in a given CHT image by providing ground truth labels')
parser.add_argument('--img_dir', metavar='image_directory', type=str, default=Path.cwd(),
                    help='Image directory: All images in this directory will be evaluated')
parser.add_argument('--inf_dir', metavar='inference_directory', type=str, default=(Path.cwd() / "inference"),
                    help='''Inference directory: All images will be coppied to here that have HSPC(_seg.npy) and CHT(_mask.png) annotations
                            - cell counts will be found at this directory''')
parser.add_argument('--model_dir', metavar='model_directory', type=str, default=Path.cwd(),
                    help='Model directory: Where state-path of fine-tuned model will be saved')
parser.add_argument('--cht_img_type', metavar='image_type', type=str, default="keyence",  # nargs='+',
                    help="""Currently supported CHT foundational models by training images:
                            "keyence": Runx-mCherry images (640x480) from Blaser lab microscope
                              - denser HSPCs in CHT region / consistent orientation
                            "chem_screen": Runx-mCherry 1806 × 1753 pixels (+-449 × 454) images from chemical screening laboratory
                              - much more spaced out with large areas of black space 
                            "combined": trained on both of these directories
                              - best to use if unsure on fit of HSPC areas""")
parser.add_argument('--hspc_img_type', metavar='image_type', type=str, default="keyence",  # nargs='+',
                    help="""Currently supported HSPC foundational models by training images:
                            "keyence": Runx-mCherry images (640x480) from Blaser lab microscope
                              - denser HSPCs in CHT region / consistent orientation
                            "chem_screen": Runx-mCherry 1806 × 1753 pixels (+-449 × 454) images from chemical screening laboratory
                              - much more spaced out with large areas of black space""")
parser.add_argument('--mode', metavar='mode', type=str, default="full",
                    help="""Running mode. Valid values:
                            - tail: outputs just predicted CHT (img_mask.png) for each region                             
                            - full: outputs predicted CHT, and directory with HSPCs imgs, and csv of HSPC counts
                            """)   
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
parser.add_argument('--cht_lr', metavar='cht_learning_rate', type=float, default=5e-5,
                    help='how quickly CHT model learns during retraining -- default 5e-5')
parser.add_argument('--hspc_lr', metavar='hspc_learning_rate', type=float, default=5e-5,
                    help='how quickly CHT model learns during retraining -- default 5e-5')
parser.add_argument('--cutoff', type=int, default=2048,
                    help='Pixel size cutoff for routing images to small vs large CHT model.')
                    
                    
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
    import a01_img_mask_preproc as prp
    import a03_cht_patch_proc as cht_proc
    import a06_deployed_loops as unf
    import a04_utils as utils

    args = parser.parse_args()
    
    model_root = '/workspace/ai_imaging_models/models'

    if args.cht_img_type == "keyence":
        cht_model_path = "keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"   
    elif args.cht_img_type == "chem_screen":
        cht_model_path = "stdgreyconv_original_08_06_2025_chem_screen_cht_training_weight_tail_ckpt.pth"
        large_cht_model_path = "stdgreyconv_original_08_07_2025_large_imgs_split_weight_tail_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"
    else:
        raise ValueError(f"Arguement --cht_img_type is needed: currently {args.cht_img_type}")        
    if args.hspc_img_type == "keyence":
        hspc_model_path = "stdgreyconv_original_08_06_2025_keyence_training_imgs_weight_hspc_ckpt.pth"
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"        
        args.patch_height = 96
        args.cht_final_dim = 640
        args.med_cell_area = 9.239933101762512
        args.ninety_five_perc_area = 14.0
    elif args.hspc_img_type == "chem_screen":
        hspc_model_path = "stdgreyconv_original_08_05_2025_chem_screen_weight_ckpt.pth"
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"        
        args.patch_height = 128
        args.cht_final_dim = 1286
        args.med_cell_area = 10.580242861831309
        args.ninety_five_perc_area = 18.0
    elif args.hspc_img_type == "combined":
        hspc_model_path = "stdgreyconv_original_08_13_2025_comb_cs_stch_weight_hspc_ckpt.pth"
        args.aug_type = "original"
        args.rgb_to_grey = "stdgreyconv"
        args.patch_height = 128
        args.med_cell_area = 9.910088
        args.ninety_five_perc_area = 16.0        
    else:
        raise ValueError(f"Arguement --hspc_img_type is needed: currently {args.hspc_img_type}")
    
    img_dir = Path(args.img_dir).expanduser().resolve()
    inf_dir = Path(args.inf_dir).expanduser().resolve()
    inf_dir.mkdir(parents=True, exist_ok=True)

    ### THIS IS WHERE WE NEED TO OPEN LABELME
    ### NOW OPEN CELLPOSE GUI FOR SEG.NPY ANNOTATION
    
    utils.copy_new_dir(img_dir, inf_dir, needed_exts = ("_seg.npy", "_mask.png"))
    
    print("First: Training for the CHT region")
    prp.png_train_test_part(Path(inf_dir),
                            Path(inf_dir) / "full_img_split",
                            perc_test = args.perc_test,
                            perc_val = args.perc_val,
                            max_dim = 2048)
    retrained_cht_model_path=unf.train_unet(root_dir = inf_dir/ "full_img_split",
                                  model_path = inf_dir,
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
                                  weighted_BCEWithLogitsLoss = True,
                                  starting_model = Path(model_root) / cht_model_path,
                                  number_non_improve = args.cht_number_non_improve)
                                  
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
                                      validation = False)
    if (Path(inf_dir) / "full_img_split" / "large_imgs").is_dir() and any((Path(inf_dir) / "full_img_split" / "large_imgs").glob("*.png")):
        ## now fine-tune 2048max model to focus on larger images 
        prp.png_train_test_part(Path(inf_dir) / "full_img_split" / "large_imgs",
                                Path(inf_dir) / "full_img_split" / "large_img_split",
                                perc_test = args.perc_test,
                                perc_val = args.perc_val,
                                max_dim = 4000)
                                
        print(f"New model state directory located at {retrained_large_cht_model_path}")                        
        retrained_large_cht_model_path=unf.train_unet(root_dir = Path(inf_dir) / "full_img_split" / "large_img_split",
                                                      model_path = Path(args.inf_dir),
                                                      output_path = Path(args.inf_dir),
                                                      aug_type= args.cht_aug_type,
                                                      rgb_to_grey=args.cht_rgb_to_grey,
                                                      train_aug_multiply = args.cht_train_aug_multiply,
                                                      batch_size = args.cht_batch_size,
                                                      learning_rate = args.cht_lr,
                                                      epochs = 100,
                                                      fract_cell_threshold=0.7,
                                                      needs_interpol = False,
                                                      mask_type = "tail",
                                                      weighted_BCEWithLogitsLoss = True,
                                                      starting_model = Path(model_root) / large_cht_model_path,
                                                      number_non_improve = args.cht_number_non_improve)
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
                                                              implementation = "Unet", 
                                                              save_prob_maps = False, 
                                                              cellprob_thresholds = np.arange(0.2, 1.00, 0.05).round(2).tolist(),
                                                              validation = False)
        for t in ("train", "test", "validation"):
            all_img_group = inf_dir / "full_img_split" /  t
            large_img_group = inf_dir / "full_img_split" / "large_img_split"/ t
            if large_img_group.exists() and all_img_group.exists():
                shutil.copytree(large_img_group, all_img_group, dirs_exist_ok=True) 
            print(f"Processing: {t} images")
            
    print(f"Input patch_height={args.patch_height}, cht_final_dim={args.cht_final_dim}")
    for t in ("train", "test", "validation"):
        cht_proc.dir_image_proc_cht(root_dir= inf_dir / "full_img_split" / t,
                                               cht_train_dir = inf_dir / "crop_and_rotated" / t,
                                               patch_dir =  inf_dir / "patches" / t,
                                               patch_height = args.patch_height,
                                               cht_final_dim = args.cht_final_dim,
                                               print_img = False,
                                               rotation_marigin = None)   
 
    print("Now retraining HSPC image directory")                                       
    retrained_hspc_model_path=unf.train_unet(root_dir = inf_dir / "patches",
                                            model_path = args.model_dir,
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
                                            weighted_BCEWithLogitsLoss = True,
                                            starting_model = Path(model_root) / hspc_model_path,
                                            number_non_improve = args.hspc_number_non_improve)
    ## now validating this new model  
    print("Running full-image validation")
    unf.run_unet(model_path = retrained_hspc_model_path,
                  root_dir = inf_dir / "patches" / "validation",
                  output_path = inf_dir,
                  aug_type = args.hspc_aug_type,
                  rgb_to_grey=args.hspc_rgb_to_grey,
                  batch_size = args.hspc_batch_size,
                  fract_cell_threshold = 0.7,
                  mask_type = "hspc",
                  implementation = "Unet",
                  save_prob_maps = True)
    
    cht_proc.assemble_probs_per_dir(image_dir =  inf_dir / "crop_and_rotated" / "validation", 
                                    patch_dir =  inf_dir / "patches" / "validation", 
                                    cht_final_dim = args.cht_final_dim,
                                    validation = True)
     



