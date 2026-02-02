
train_count \
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_2026_samp" \
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/cs_test_after_loader1" \
  --mode full \
  --cht_starting_model chem_screen \
  --hspc_starting_model chem_screen
  --cht_number_non_improve 5 \
  --hspc_number_non_improve 10

train_count \
  --img_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/test_mip" \
  --inf_dir "~/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/comb_test_after_loader1" \
  --mode full \
  --cht_starting_model keyence \
  --hspc_starting_model combined \
  --cht_number_non_improve 5 \
  --hspc_number_non_improve 10

