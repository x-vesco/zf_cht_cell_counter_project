IMG_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_2026"
INF_ROOT="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/chemscreen_loop_complete"
MODEL_DIR="/workspace/ai_imaging_models/models"

for lr in 0.00003 0.0001; do
  for rgb_to_grey in pick_red stdgreyconv; do
    for aug_type in normalize_original original; do

      CURRENT_DIR="${INF_ROOT}/${rgb_to_grey}X${aug_type}X${lr}"
      train_count \
        --img_dir "$IMG_DIR" \
        --inf_dir "$CURRENT_DIR" \
        --mode full \
        --model_dir "$MODEL_DIR" \
        --cht_starting_model none \
        --hspc_starting_model none \
        --cht_model_architecture Unet \
        --hspc_model_architecture Unet \
        --cht_rgb_to_grey "$rgb_to_grey" \
        --hspc_rgb_to_grey "$rgb_to_grey" \
        --cht_aug_type "$aug_type" \
        --hspc_aug_type "$aug_type" \
        --cht_lr "$lr" \
        --hspc_lr "$lr" \
        --cht_number_non_improve 10 \
        --hspc_number_non_improve 25 \
        --cht_batch_size 8 \
        --hspc_batch_size 16 \
        --perc_test 0.10 \
        --perc_val 0.10

    done
  done
done
