import argparse

parser = argparse.ArgumentParser(description='Run a pre-trained model to quantify the number of HSPCs in a given CHT image')
parser.add_argument('--img_dir', metavar='image_directory', type=str, default=os.getcwd(),
                    help='Image directory: All images in this directory will be evaluated')
parser.add_argument('--img_type', metavar='image_type', type=str, default="keyence",  # nargs='+',
                    help="""Currently supported trained models by training images:
                            "keyence": Runx-mCherry images (640x480) from Blaser lab microscope
                              - denser HSPCs in CHT region / consistent orientation
                            "chem_screen": Runx-mCherry 1806 × 1753 pixels (+-449 × 454) images from chemical screening laboratory
                              - much more spaced out with large areas of black space
                            "combined": trained on both of these directories
                              - best to use if unsure on fit but is much worse especially at predicting CHT region
                                  """)
parser.add_argument('--mode', metavar='mode', type=str, default="full",
                    help="""Running mode. Valid values:
                            - tail: outputs just predicted CHT (img_mask.png) for each region                             
                            - full: outputs predicted CHT, and directory with HSPCs imgs, and csv of HSPC counts
                            """)                                  
parser.add_argument('--output_dir', metavar='output_directory', type=str, default=os.path.join(os.getcwd(), "results"),
                    help='Image directory: All images in this directory will be evalulated')
parser.add_argument('--batch_size', metavar='batch_size', type=int, default=16,
                    help='Batch size used for predictions - Larger batch sizes increase speed but need greater GPU availability')

args = parser.parse_args()

if __name__ == "__main__":
    import numpy as np
    import copy 
    import sys 
    import shutil

    ## loading in all functions to complete pipeline
    import a03_cht_patch_proc as cht_proc
    import a06_deployed_loops as unf

    model_root = '/workspace/ai_imaging_models/models'

    if args.img_type == "keyence":
        cht_model_path = "keyence_cht_stdgreyconv_original_04_02_2025_ckpt.pth'
        hspc_model_path = "stdgreyconv_original_08_06_2025_keyence_training_imgs_weight_hspc_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"   
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"        
        args.patch_height = 96
        args.cht_final_dim = 
        args.med_cell_area = 9.239933101762512
        ninety_five_perc_area = 14.0
    elif args.img_type == "chem_screen":
        cht_model_path = ""
        hspc_model_path = "stdgreyconv_original_08_05_2025_patches_weight_ckpt.pth"
        args.cht_aug_type = "original"
        args.cht_rgb_to_grey = "stdgreyconv"   
        args.hspc_aug_type = "original"
        args.hspc_rgb_to_grey = "stdgreyconv"        
        args.patch_height = 128
        args.cht_final_dim = 1286
        args.med_cell_area = 10.580242861831309
        args.ninety_five_perc_area = 18.0
    elif args.img_type == "combined":
        cht_model_path = 
        hspc_model_path = 
        args.aug_type = "original"
        args.rgb_to_grey = "stdgreyconv"
        args.patch_height = 
        args.med_cell_area = 9.910088
        args.ninety_five_perc_area = 16.0        
    else:
        raise ValueError(f"Arguement --img_type is needed: currently {args.img_type}")
    
    new_img_dir = args.output_dir
    new_img_dir = os.path.expanduser(new_img_dir)
    if not os.path.isabs(new_img_dir):
        new_img_dir = os.path.join(os.getcwd(), new_img_dir)
    new_img_dir = os.path.normpath(new_img_dir)
    if not os.path.isdir(new_img_dir):
        os.makedirs(new_img_dir, exist_ok=True)
        
    unf.run_unet(model_path = cht_model_path,
              root_dir = root_dir,
              output_path = root_dir,
              aug_type = args.aug_type,
              rgb_to_grey= args.rgb_to_grey,
              batch_size = args.batch_size,
              fract_cell_threshold = 0.7,
              needs_interpol = False,
              mask_type = "tail",
              implementation = "Unet",
              save_prob_maps = False)
              
   if args.mode == "full":           
        cht_proc.dir_image_proc_cht(root_dir =  new_img_dir,
                                              cht_train_dir = os.path.join(new_img_dir, "crop_and_rotated"),
                                              patch_dir =  os.path.join(new_img_dir, "patches"),
                                              patch_height = args.patch_height,
                                              cht_final_dim = args.cht_final_dim,
                                              print_img = False)           
        ## creates _probs.npy 
        unf.run_unet(model_path = hspc_model_path,
                      root_dir = os.path.join(new_img_dir, "patches"),
                      output_path = new_img_dir,
                      aug_type = args.aug_type,
                      rgb_to_grey=args.rgb_to_grey,
                      batch_size = args.batch_size,
                      fract_cell_threshold = 0.7,
                      needs_interpol = False,
                      mask_type = "hspc",
                      implementation = "Unet",
                      save_prob_maps = True)
                      
        img_proc.assemble_probs_per_dir(image_dir = os.path.join(new_img_dir, "crop_and_rotated"), 
                                        patch_dir = os.path.join(new_img_dir, "patches"), 
                                        cht_final_dim = args.cht_final_dim,
                                        validation = False)
        
            
      
      

