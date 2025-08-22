import sys
import os
import copy 

# preprend src path first
current_dir = os.path.dirname(__file__)
src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
sys.path.insert(0, src_path)

# importing modules
from zf_cht_cell_counter import a01_img_mask_preproc as prp
from zf_cht_cell_counter import a02_dataset_transformations as tfm
from zf_cht_cell_counter import a03_cht_patch_proc as cht_proc
from zf_cht_cell_counter import a06_deployed_loops as unf

  ## model directory
model_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')
  ## where csv -- metrics will be saved
output_path = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output')

  ## directories for ground truth labels
stitched_10x_gt_masks = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations')
chem_screen_gt_masks = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_temp_root')

  ## directories for intermediate rotated/cropped full fish images
stitched_10x_cht_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/wgt_stch_cht_rot_crop')
chem_screen_cht_dir = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/wgt_cs_cht_rot_crop')

 ## directories for created patches
 ## one contains 10x stitches images -- the other chem screen images
 ## goal is to create tail model corsely trained on stitched 10x and then "fine-tune" on chem screen images
stitched_10x_hspcs_patches = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/wgt_stch_hspcs_patch')
chem_screen_hspcs_patches = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/wgt_cs_hspcs_patch')

  ## creating overlapping CHT patches in patch_dir
cht_final_dim, ph = cht_proc.dir_image_proc_cht(root_dir = chem_screen_gt_masks,
                                                cht_train_dir = chem_screen_cht_dir,
                                                patch_dir = chem_screen_hspcs_patches,
                                                cht_final_dim = None, 
                                                patch_height = None,
                                                print_img = False, 
                                                create_weight_maps = True,
                                                rotation_marigin = None)
                                               
   ## using that found patch height to create patches on stitched images
cht_final_dim, ph = cht_proc.dir_image_proc_cht(root_dir = stitched_10x_gt_masks,
                                                cht_train_dir = stitched_10x_cht_dir,
                                                patch_dir = stitched_10x_hspcs_patches,
                                                cht_final_dim = None, 
                                                patch_height = ph,
                                                print_img = False, 
                                                create_weight_maps = True,
                                                rotation_marigin = None)
                                                
# directory for both train_test splits
stitched_10x_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/wgt_stch_hspcs_patch_split')
chem_screen_new = os.path.expanduser('~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/wgt_cs_hspcs_patch_split')
# creating pngs for .json where black=bg 1(255,255,255)=ROI (CHT region)

prp.png_train_test_part(stitched_10x_hspcs_patches, stitched_10x_new, perc_test = 0.2)
prp.png_train_test_part(chem_screen_hspcs_patches, chem_screen_new, perc_test = 0.2)

tenx_model_path = unf.train_unet(root_dir = stitched_10x_new,
               model_path = model_dir,
               output_path = output_path,
               aug_type='original',
               rgb_to_grey='stdgreyconv',
               train_aug_multiply = 3,
               batch_size = 32,
               learning_rate = 3e-4,
               epochs = 100,
               fract_cell_threshold=0.7,
               needs_interpol = False,
               mask_type = "hspc",
               weighted_BCEWithLogitsLoss = True,
               starting_model = None,
               number_non_improve = 10)

if not os.path.exists(tenx_model_path):
  tenx_model_path = os.path.expanduser(tenx_model_path)


## lower learning rate to retain old image weights 
unf.train_unet(root_dir = chem_screen_new,
               model_path = model_dir,
               output_path = output_path,
               aug_type='original',
               rgb_to_grey='stdgreyconv',
               train_aug_multiply = 3,
               batch_size = 32,
               learning_rate = 5e-5,
               epochs = 100,
               fract_cell_threshold=0.7,
               needs_interpol = False,
               mask_type = "hspc",
               weighted_BCEWithLogitsLoss = True,
               starting_model = tenx_model_path,
               number_non_improve = 20)

