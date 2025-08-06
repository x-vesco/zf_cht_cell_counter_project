import copy
import sys
import os
current_dir = os.path.dirname(__file__)
build_path = current_dir.replace(os.path.basename(current_dir), "build")
# prepend so it’s searched before everything else
sys.path.insert(0, build_path)

## loading in all functions to complete pipeline
import a01_img_mask_preproc as prp
import a02_dataset_transformations as tfm
import a06_deployed_loops as unf

# root directory
root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations')
# model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

# new image directory for gfp images !!
# gfp_root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/Runx_wnt3a_26april19_tail_annotation')
# gfp_new_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/gfp_train_test_split')

# directory for chem_screen images
chem_screen_root_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root')
chem_screen_new_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_cht_training')
## creating pngs for .json where black=bg 1(255,255,255)=ROI (CHT region)

 ## json to png conv for masks 
 ## prp.gen_all_labelme(gfp_root_dir)
prp.gen_all_labelme(chem_screen_root_dir)

 ## all images should be test images
 ## prp.png_train_test_part(gfp_root_dir, gfp_new_dir, perc_test = 1.0)
prp.png_train_test_part(chem_screen_root_dir,
                        chem_screen_new_dir,
                        perc_test = 0.2,
                        perc_val = None,
                        max_dim = 2048)

new_model_path=unf.train_unet(root_dir = chem_screen_new_dir,
                model_path = model_dir,
                output_path = output_path,
                aug_type="original",
                rgb_to_grey="stdgreyconv",
                train_aug_multiply = 5,
                batch_size = 8,
                learning_rate = 5e-4,
                epochs = 100,
                fract_cell_threshold=0.7,
                needs_interpol = False,
                mask_type = "tail",
                weighted_BCEWithLogitsLoss = False,
                starting_model = None,
                number_non_improve = 10)

