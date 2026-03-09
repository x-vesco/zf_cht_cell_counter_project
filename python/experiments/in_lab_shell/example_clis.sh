#!/usr/bin/env python3

## this is the "script" I am creating to run micro-sam training!
conda activate micro-sam_env
python train_micro_sam.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/originalX5e-5Xpick_red/patches"  --model_dir "/workspace/ai_imaging_models/models/micro_sam" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam" --dest_dir_name "mip_micro_sam" --model_type "vit_b_lm" --max_epochs 50

conda activate sdst_env
python train_stardist.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/patches" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist" --model_dir "/workspace/ai_imaging_models/models/stardist" --max_epochs 500

conda activate micro-sam_env
python run_micro_sam.py --dir_path "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/patches/validation" --pred_path "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/patches/validation_microsam" --model_dir "/workspace/ai_imaging_models/models/micro_sam" --checkpoint_name "micro_sam_vit_b_lm_10212025" --model_type "vit_b_lm"

conda activate sdst_env
python run_stardist.py --patch_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/patches/validation_stardist" --model_dir "/workspace/ai_imaging_models/models/stardist" --local_name "stardist_vers_fluo_finetune" --scale_factor 2

conda activate tail_label
python run_SAM.py --test_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root/patches/validation" --pred_path "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root/patches/validation_cellpose_sam" --pretrained_model "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root_cpsam_090125_lr5e-05_ft1.0_ct-0.5_ep400"


## now training on crop-and-rotated images to show importance of patching

## first micro_sam
conda activate micro-sam_env
python train_micro_sam.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_comb_temp/crop_and_rotated"  --model_dir "/workspace/ai_imaging_models/models/micro_sam/croprot" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam" --dest_dir_name "croprot_micro_sam_new_split" --model_type "vit_b_lm" --scale_factor 1 --max_epochs 500


## then stardist
conda activate sdst_env
python train_stardist.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_comb_temp/crop_and_rotated" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist" --model_dir "/workspace/ai_imaging_models/models/stardist/croprot" --scale_factor 1 --max_epochs 500


## finally cellpose-sam model
conda activate tail_label
python run_SAM.py --test_dir  "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_comb_temp/crop_and_rotated/validation" \
--pretrained_model "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_tail_image_annotations_cpsam_090125_lr5e-05_ft0.4_ct-1_ep20" \
--flow_threshold 0.4 \
--validation True
--cellprob_threshold -1 \
--scale_factor 1


## redoing for chemical screening images

conda activate micro-sam_env
python train_micro_sam.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_split_test_post/crop_and_rotated"  --model_dir "/workspace/ai_imaging_models/models/micro_sam/mip_croprot" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam" --dest_dir_name "mip_cs_croprot_micro_sam" --model_type "vit_b_lm" --max_epochs 500


## then stardist
conda activate sdst_env
python train_stardist.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_comb_temp/crop_and_rotated" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist" --model_dir "/workspace/ai_imaging_models/models/stardist/croprot" --scale_factor 1 --max_epochs 500


## finally cellpose-sam model
conda activate tail_label
python run_SAM.py --test_dir  "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_comb_temp/crop_and_rotated/validation" \
--pretrained_model "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/fitting_tail_image_annotations_cpsam_090125_lr5e-05_ft0.4_ct-1_ep20" \
--flow_threshold 0.4 \
--validation True
--cellprob_threshold -1 \
--scale_factor 1

## CREATING Z-STACKS FOR IN LAB IMAGES
python create_inlab_mip.py --iter_dir "~/network/X/Labs/Blaser/staff/keyence imaging data/Konur/d_drive/AI Manuscript Images/06172024/runx_mCherry_inX_06172024" --basename "runx_mcherry_inX_mtd_72hpf_06242024_red" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images" --annotation_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations"
python create_inlab_mip.py --iter_dir "~/network/X/Labs/Blaser/staff/keyence imaging data/Konur/d_drive/AI Manuscript Images/07022024/runx_mCherry_inX_07022024" --basename "runx_mcherry_inX_mtd_96hpf_07022024_red" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images" --annotation_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations"

  ## now for 40X images
python create_inlab_mip.py --iter_dir "~/network/X/Labs/Blaser/staff/keyence imaging data/Konur/d_drive/AI Manuscript Images/06172024/runx_mCherry_inX_06172024" --basename "runx_mcherry_inX_mtd_72hpf_06242024_red" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images" --annotation_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/tail_image_annotations"

### now to get the .roi agreemenet with Annika's counts
run_count \
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images" \
  --img_type keyence \
  --mode full \
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_images_keyence" \
  --batch_size 2 \
  --roi_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images"

run_count \
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/uw_images" \
  --img_type keyence \
  --mode full \
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/uw_images_inference" \
  --batch_size 2 \
  --hspc_nd2_chan 0 \
  --cht_nd2_chan 1


## TRAINING ON KEYENCE IMAGES
train_count \
  --img_dir "$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images" \
  --inf_dir "$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_split" \
  --mode full \
  --model_dir "/workspace/ai_imaging_models/models" \
  --cht_starting_model none \
  --hspc_starting_model none \
  --cht_model_architecture Unet \
  --hspc_model_architecture Unet \
  --rgb_to_grey stdgreyconv \
  --cht_aug_type normalize_original \
  --hspc_aug_type normalize_original \
  --cutoff 2048 \
  --cht_lr 2e-4 \
  --hspc_lr 2e-4 \
  --cht_number_non_improve 10 \
  --hspc_number_non_improve 20 \
  --cht_batch_size 16 \
  --hspc_batch_size 32 \
  --perc_test 0.10 \
  --perc_val 0.10


## now running for MIP images
  ## for micro-sam we used (64,64) patches with 8x scale-up to create (512,512) patches
CUDA_VISIBLE_DEVICES=1 python train_micro_sam.py \
  --original_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/normalize_originalX3e-4Xpick_red/patches \
  --model_dir /workspace/ai_imaging_models/models/micro_sam \
  --output_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam \
  --dest_dir_name mip_micro_sam \
  --model_type vit_b_lm \
  --max_epochs 100 \
  --patch_shape 512 \
  --scale_factor 8

CUDA_VISIBLE_DEVICES=1 python run_micro_sam.py --dir_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/normalize_originalX3e-4Xpick_red/patches/validation \
    --pred_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/mip_keyence_loop_complete/validation_micro_sam \
    --model_dir /workspace/ai_imaging_models/models/micro_sam \
    --checkpoint_name "micro_sam_vit_b_lm_01192026" \
    --final_hw 512 \
    --model_type "vit_b_lm"


  ## for stardist we used (64.64) patches with 4x scale-up to create (256, 256) patches
conda activate sdst_env
CUDA_VISIBLE_DEVICES=1 python train_stardist.py \
  --original_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/normalize_originalX3e-4Xpick_red/patches \
  --model_dir /workspace/ai_imaging_models/models/stardist \
  --local_name mip_keyence_vers_fluo_2d \
  --starting_stardist_model 2D_versatile_fluo \
  --scale_factor 4 \
  --total_memory 10000

conda activate sdst_env
CUDA_VISIBLE_DEVICES=1 python run_stardist.py --patch_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/validation_stardist \
--model_dir /workspace/ai_imaging_models/models/stardist \
--local_name mip_keyence_vers_fluo_2d \
--final_hw 256

CUDA_VISIBLE_DEVICES=1 python SAM_by_epoch.py \
  --parent_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/normalize_originalX3e-4Xpick_red/patches \
  --model_save_path /workspace/ai_imaging_models/models/cellpose_sam \
  --output_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose_sam \
  --flow_thresholds 0.4 0.7 1.0 \
  --cellprob_thresholds -1.0 -0.5 0.0 \
  --learning_rates 5e-5 \
  --max_epochs 500 \
  --epoch_interval 10 \
  --weight_decay 0.01 \
  --final_hw 256 \
  --starting_model cpsam

python SAM_by_epoch.py \
  --parent_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/ex/patches \
  --model_save_path /workspace/ai_imaging_models/models/cellpose_sam \
  --output_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose_sam \
  --flow_thresholds 0.4 \
  --cellprob_thresholds  0.0 \
  --learning_rates 5e-5 \
  --max_epochs 50 \
  --epoch_interval 10 \
  --weight_decay 0.01 \
  --final_hw 256 \
  --starting_model cpsam



## best values for Keyence images
train_count \
  --img_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images \
  --inf_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/approved_approach \
  --mode full \
  --model_dir /workspace/ai_imaging_models/models \
  --cht_starting_model none \
  --hspc_starting_model none \
  --cht_model_architecture Unet \
  --hspc_model_architecture Unet \
  --rgb_to_grey pick_red \
  --cht_aug_type normalize_original \
  --hspc_aug_type original \
  --cutoff 2048 \
  --cht_lr 2e-4 \
  --hspc_lr 3e-4 \
  --cht_number_non_improve 10 \
  --hspc_number_non_improve 25 \
  --cht_batch_size 8 \
  --hspc_batch_size 16 \
  --perc_test 0.10 \
  --perc_val 0.10

##--------------------- now running for chem_screen images----------------------
  ## for micro-sam we used (128.128) patches with 8x scale-up to create (512,512) patches
CUDA_VISIBLE_DEVICES=1 python ms_train.py \
  --img_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/stdgreyconvXnormalize_originalX0.00003/patches \
  --model_dir /workspace/ai_imaging_models/models/micro_sam \
  --output_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam \
  --dest_dir_name ms_cs_n_func \
  --model_type vit_b_lm \
  --max_epochs 500 \
  --patch_shape 512

CUDA_VISIBLE_DEVICES=1 python run_micro_sam.py --dir_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/normalize_originalX3e-4Xpick_red/patches/validation \
    --pred_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/validation_micro_sam \
    --model_dir /workspace/ai_imaging_models/models/micro_sam \
    --checkpoint_name "micro_sam_vit_b_lm_01192026" \
    --final_hw 512 \
    --model_type "vit_b_lm"


  ## for stardist we used (64.64) patches with 4x scale-up to create (256, 256) patches
conda activate sdst_env
CUDA_VISIBLE_DEVICES=1 python train_stardist.py \
  --original_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/stdgreyconvXnormalize_originalX0.00003/patches \
  --model_dir /workspace/ai_imaging_models/models/stardist \
  --local_name chem_screen_vers_fluo_2d \
  --starting_stardist_model 2D_versatile_fluo \
  --final_hw 256 \
  --total_memory 30000

conda activate sdst_env
CUDA_VISIBLE_DEVICES=1 python run_stardist.py --patch_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/chem_screen_validation_stardist/validation \
--model_dir /workspace/ai_imaging_models/models/stardist \
--local_name chem_screen_vers_fluo_2d \
--final_hw 256

CUDA_VISIBLE_DEVICES=1 python SAM_by_epoch.py \
  --parent_dir  $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/stdgreyconvXnormalize_originalX0.00003/patches \
  --model_save_path /workspace/ai_imaging_models/models/cellpose_sam \
  --output_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose_sam \
  --flow_thresholds 0.4 0.7 1.0 \
  --cellprob_thresholds -1.0 -0.5 0.0 \
  --learning_rates 5e-5 \
  --max_epochs 500 \
  --epoch_interval 10 \
  --weight_decay 0.01 \
  --final_hw 256 \
  --starting_model cpsam

python SAM_by_epoch.py \
  --parent_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/ex/patches \
  --model_save_path /workspace/ai_imaging_models/models/cellpose_sam \
  --output_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose_sam \
  --flow_thresholds 0.4 \
  --cellprob_thresholds  0.0 \
  --learning_rates 5e-5 \
  --max_epochs 50 \
  --epoch_interval 10 \
  --weight_decay 0.01 \
  --final_hw 256 \
  --starting_model cpsam


## best values for Keyence images
train_count \
  --img_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images \
  --inf_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/approved_approach \
  --mode full \
  --model_dir /workspace/ai_imaging_models/models \
  --cht_starting_model none \
  --hspc_starting_model none \
  --cht_model_architecture Unet \
  --hspc_model_architecture Unet \
  --rgb_to_grey pick_red \
  --cht_aug_type normalize_original \
  --hspc_aug_type original \
  --cutoff 2048 \
  --cht_lr 2e-4 \
  --hspc_lr 3e-4 \
  --cht_number_non_improve 10 \
  --hspc_number_non_improve 25 \
  --cht_batch_size 8 \
  --hspc_batch_size 16 \
  --perc_test 0.10 \
  --perc_val 0.10

train_count \
  --img_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images \
  --inf_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/approved_approach \
  --mode full \
  --model_dir /workspace/ai_imaging_models/models \
  --cht_starting_model none \
  --hspc_starting_model none \
  --cht_model_architecture Unet \
  --hspc_model_architecture Unet \
  --rgb_to_grey pick_red \
  --cht_aug_type normalize_original \
  --hspc_aug_type original \
  --cutoff 2048 \
  --cht_lr 2e-4 \
  --hspc_lr 3e-4 \
  --cht_number_non_improve 10 \
  --hspc_number_non_improve 25 \
  --cht_batch_size 8 \
  --hspc_batch_size 16 \
  --perc_test 0.10 \
  --perc_val 0.10

train_count \
  --img_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images \
  --inf_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_complete/alternative_approach \
  --mode full \
  --model_dir /workspace/ai_imaging_models/models \
  --cht_starting_model none \
  --hspc_starting_model none \
  --cht_model_architecture Unet \
  --hspc_model_architecture Unet \
  --rgb_to_grey pick_red \
  --cht_aug_type normalize_original \
  --hspc_aug_type hspcs \
  --cutoff 2048 \
  --cht_lr 3e-4 \
  --hspc_lr 3e-4 \
  --cht_train_aug_multiply 5 \
  --hspc_train_aug_multiply 5 \
  --cht_number_non_improve 10 \
  --hspc_number_non_improve 25 \
  --cht_batch_size 8 \
  --hspc_batch_size 16 \
  --perc_test 0.10 \
  --perc_val 0.10

train_count \
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/labelled/uw_images" \
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/uw_images_training" \
  --mode full \
  --cht_nd2_chan GREY \
  --hspc_nd2_chan R \
  --nd2_rgb_index GR \
  --rgb_to_grey stdgreyconv \
  --cht_starting_model keyence \
  --hspc_starting_model keyence

python train_micro_sam.py \
  --original_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/stdgreyconvXnormalize_originalX0.00003/patches \
  --model_dir /workspace/ai_imaging_models/models/micro_sam \
  --output_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam \
  --dest_dir_name micro_sam_chem_screen \
  --model_type vit_b_lm \
  --max_epochs 100 \
  --patch_shape 512

CUDA_VISIBLE_DEVICES=1 python run_micro_sam.py --dir_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/stdgreyconvXnormalize_originalX0.00003/patches/validation \
    --pred_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete/validation_micro_sam \
    --model_dir /workspace/ai_imaging_models/models/micro_sam \
    --checkpoint_name "micro_sam_chem_screen_vit_b_lm_01232026" \
    --final_hw 512 \
    --model_type "vit_b_lm"

  ## LOOPS FOR ALL IMAGES (KEYENCE+CHEM SCREEN) COMBINED
CUDA_VISIBLE_DEVICES=1 python train_micro_sam.py \
  --original_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_all_stch/patches \
  --model_dir /workspace/ai_imaging_models/models/micro_sam \
  --output_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam \
  --dest_dir_name micro_sam_comb_all \
  --model_type vit_b_lm \
  --max_epochs 100 \
  --patch_shape 512

conda activate sdst_env
CUDA_VISIBLE_DEVICES=1 python train_stardist.py \
  --original_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_all_stch/patches \
  --model_dir /workspace/ai_imaging_models/models/stardist \
  --local_name all_comb_vers_fluo_2d \
  --starting_stardist_model 2D_versatile_fluo \
  --final_hw 256 \
  --total_memory 30000

CUDA_VISIBLE_DEVICES=1 python SAM_by_epoch.py \
  --parent_dir  $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_all_stch/patches \
  --model_save_path /workspace/ai_imaging_models/models/cellpose_sam \
  --output_path $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/cellpose_sam \
  --flow_thresholds 0.4 0.7 1.0 \
  --cellprob_thresholds -0.5 0.0 \
  --learning_rates 5e-5 \
  --max_epochs 500 \
  --epoch_interval 10 \
  --weight_decay 0.01 \
  --final_hw 256 \
  --starting_model cpsam

python imr_train_micro_sam.py \
  --img_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/fullimg_keyence/full_img_split \
  --model_dir /workspace/ai_imaging_models/models/micro_sam/test_run \
  --output_dir $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam/test_run \
  --model_type vit_b_lm \
  --patch_size 512 \
  --batch_size 1 \
  --max_epochs 10 \
  --epoch_interval 10 \
  --n_objects_per_batch 2 \
  --train_instance_segmentation True \
  --rgb_to_grey pick_red \
  --scale_factor 2

