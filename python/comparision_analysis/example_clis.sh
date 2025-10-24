## this is the "script" I am creating to run micro-sam training!

conda activate micro-sam_env
python train_micro_sam.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/patches"  --model_dir "/workspace/ai_imaging_models/models/micro_sam" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/micro_sam" --dest_dir_name "micro_sam_new_split" --model_type "vit_b_lm" --max_epochs 30

conda activate sdst_env
python train_stardist.py --original_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch" --output_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/stardist" --model_dir "/workspace/ai_imaging_models/models/stardist" --max_epochs 500

conda activate micro-sam_env
python run_micro_sam.py --dir_path "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/patches/validation" --pred_path "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/patches/validation_microsam" --model_dir "/workspace/ai_imaging_models/models/micro_sam" --checkpoint_name "micro_sam_vit_b_lm_10212025" --model_type "vit_b_lm"

conda activate sdst_env
python run_stardist.py --patch_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/comb_cs_stch/patches/validation_stardist" --model_dir "/workspace/ai_imaging_models/models/stardist" --local_name "stardist_vers_fluo_finetune" --scale_factor 2

conda activate tail_label
python run_SAM.py --test_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root/patches/validation" --pred_path "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root/patches/validation_cellpose_sam" --pretrained_model "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root_cpsam_090125_lr5e-05_ft1.0_ct-0.5_ep400"
