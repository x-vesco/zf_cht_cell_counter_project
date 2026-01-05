INF_ROOT="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/mip_keyence_loop_arch"
IMG_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/keyence_mip_images"
MODEL_DIR="/workspace/ai_imaging_models/models"

for arch in Unet attention r2unet; do
  for hspc_lr in 5e-5 3e-4; do
      for hspc_rgb_to_grey in pick_red stdgreyconv; do

      CURRENT_DIR="${INF_ROOT}/${arch}X${hspc_lr}X${hspc_rgb_to_grey}"

      train_count \
        --img_dir "$IMG_DIR" \
        --inf_dir "$CURRENT_DIR" \
        --mode full \
        --model_dir "$MODEL_DIR" \
        --cht_starting_model none \
        --hspc_starting_model none \
        --cht_model_architecture "$arch" \
        --hspc_model_architecture "$arch" \
        --cht_rgb_to_grey pick_red \
        --hspc_rgb_to_grey "$hspc_rgb_to_grey" \
        --cht_aug_type normalize_original \
        --hspc_aug_type original \
        --cht_lr 2e-4 \
        --hspc_lr "$hspc_lr" \
        --cht_number_non_improve 10 \
        --hspc_number_non_improve 25 \
        --cht_batch_size 8 \
        --hspc_batch_size 16 \
        --perc_test 0.10 \
        --perc_val 0.10

    done
  done
done
