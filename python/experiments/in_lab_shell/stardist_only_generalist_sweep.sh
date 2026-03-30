#!/usr/bin/env bash
set -euo pipefail

unset LD_LIBRARY_PATH

if [[ $# -ge 1 ]]; then
  IMG_DIR_INPUT="$1"
elif [[ -n "${IMG_DIR:-}" ]]; then
  IMG_DIR_INPUT="$IMG_DIR"
else
  echo "Usage: $0 <img_dir_with_train_test_validation>"
  echo "   or: IMG_DIR=<img_dir_with_train_test_validation> sbatch $0"
  exit 1
fi

IMG_DIR="$(realpath "$IMG_DIR_INPUT")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MODEL_DIR="/workspace/ai_imaging_models/models"
OUTPUT_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output"

MAX_EPOCHS="${MAX_EPOCHS:-500}"
EPOCH_INTERVAL="${EPOCH_INTERVAL:-10}"
F_ONE_NONIMPROVE="${F_ONE_NONIMPROVE:-50}"
RGB_TO_GREY="${RGB_TO_GREY:-pick_red}"
FINAL_HW="${FINAL_HW:-}"
SCALE_FACTOR="${SCALE_FACTOR:-}"
NO_CHT="${NO_CHT:-0}"
DRY_RUN="${DRY_RUN:-0}"
PARALLEL_JOBS="${PARALLEL_JOBS:-1}"
IMG_TYPE="${IMG_TYPE:-keyence}"
SAVE_VAL_PREDS="${SAVE_VAL_PREDS:-1}"
VAL_SAVE_SUBDIR="${VAL_SAVE_SUBDIR:-validation}"

STARDIST_GENERALIST_DIAMETER="${STARDIST_GENERALIST_DIAMETER:-22.0}"
STARDIST_CONDA_ENV="${STARDIST_CONDA_ENV:-sdst_env}"
PERCENTS_STR="${PERCENTS:-50 75 100}"
read -r -a PERCENTS <<< "$PERCENTS_STR"

run_one() {
  local pct="$1"

  local goal_diameter
  goal_diameter="$(awk -v b="$STARDIST_GENERALIST_DIAMETER" -v p="$pct" 'BEGIN { printf "%.4f", b * p / 100.0 }')"

  local model_dir="$MODEL_DIR/gen_swp/full_img/${IMG_TYPE}/stardist_${pct}pct"
  local output_dir="$OUTPUT_DIR/gen_swp/full_img/${IMG_TYPE}/stardist_${pct}pct"
  local val_save_dir="$output_dir/${VAL_SAVE_SUBDIR}"
  mkdir -p "$model_dir" "$output_dir"

  local common_args=(
    --img_dir "$IMG_DIR"
    --model_dir "$model_dir"
    --output_dir "$output_dir"
    --max_epochs "$MAX_EPOCHS"
    --epoch_interval "$EPOCH_INTERVAL"
    --f_one_nonimprove "$F_ONE_NONIMPROVE"
    --rgb_to_grey "$RGB_TO_GREY"
    --goal_diameter "$goal_diameter"
  )

  if [[ -n "$FINAL_HW" ]]; then
    common_args+=(--final_hw "$FINAL_HW")
  fi
  if [[ -n "$SCALE_FACTOR" ]]; then
    common_args+=(--scale_factor "$SCALE_FACTOR")
  fi
  if [[ "$NO_CHT" =~ ^(1|yes|true)$ ]]; then
    common_args+=(--no_cht)
  fi
  if [[ "$SAVE_VAL_PREDS" =~ ^(1|yes|true)$ ]]; then
    common_args+=(--val_save_dir "$val_save_dir")
  fi

  local cmd=(
    conda run -n "$STARDIST_CONDA_ENV" python
    "$REPO_ROOT/python/experiments/stardist/hybrid_train_stardist.py"
    "${common_args[@]}"
    --starting_stardist_model "${STARDIST_STARTING_MODEL:-2D_versatile_fluo}"
    --local_name "${STARDIST_LOCAL_NAME:-stardist_vers_fluo_finetune}"
  )

  echo "[RUN] model=stardist pct=$pct goal_diameter=$goal_diameter"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[DRY_RUN] '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return 0
  fi

  "${cmd[@]}"
}

for pct in "${PERCENTS[@]}"; do
  run_one "$pct" || exit 1
done

echo "[DONE] All StarDist runs completed successfully."
