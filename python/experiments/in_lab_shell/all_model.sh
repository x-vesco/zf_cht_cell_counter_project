$SDST_DIAM=22.0
$CP_DIAM=30

CUDA_VISIBLE_DEVICES=0 \
bash python/experiments/in_lab_shell/test_generalist_sweep.sh $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/fullimg_keyence/full_img_split

CUDA_VISIBLE_DEVICES=0 \
NO_CHT=1 IMG_TYPE=keyence bash python/experiments/in_lab_shell/test_generalist_sweep.sh $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/generalist_sweep_gt/keyence/full_img_split

CUDA_VISIBLE_DEVICES=1 \
NO_CHT=1 IMG_TYPE=chem_screen bash python/experiments/in_lab_shell/test_generalist_sweep.sh $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/found_model_comparision/generalist_sweep_gt/chem_screen/full_img_split
