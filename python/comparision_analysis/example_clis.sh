#!/usr/bin/env python3

## this is the "script" I am creating to run micro-sam training!
conda activate micro-sam_env
python train_micro_sam.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/patches"  --model_dir "/workspace/ai_imaging_models/models/micro_sam" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam" --dest_dir_name "micro_sam_new_split" --model_type "vit_b_lm" --max_epochs 30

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
python train_micro_sam.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/chem_screen_comb_temp/crop_and_rotated"  --model_dir "/workspace/ai_imaging_models/models/micro_sam/croprot" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam" --dest_dir_name "cs_croprot_micro_sam_new_split" --model_type "vit_b_lm" --scale_factor 1 --max_epochs 500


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
