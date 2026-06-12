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
MODEL_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models"
OUTPUT_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output"

MAX_EPOCHS="${MAX_EPOCHS:-500}"
EPOCH_INTERVAL="${EPOCH_INTERVAL:-10}"
F_ONE_NONIMPROVE="${F_ONE_NONIMPROVE:-50}"
TOTAL_MEMORY="${TOTAL_MEMORY:-48000}"
RGB_TO_GREY="${RGB_TO_GREY:-pick_red}"
FINAL_HW="${FINAL_HW:-}"
SCALE_FACTOR="${SCALE_FACTOR:-}"
USE_GOAL_DIAMETER="${USE_GOAL_DIAMETER:-1}"
NO_CHT="${NO_CHT:-0}"
CROP_TO_CHT_BBOX="${CROP_TO_CHT_BBOX:-0}"
CHT_BBOX_HALO="${CHT_BBOX_HALO:-5}"
DRY_RUN="${DRY_RUN:-0}"
PARALLEL_JOBS="${PARALLEL_JOBS:-1}"
IMG_TYPE="${IMG_TYPE:-keyence}"
SPLIT_TYPE="${SPLIT_TYPE:-full_img}"
SAVE_VAL_PREDS="${SAVE_VAL_PREDS:-1}"
VAL_SAVE_SUBDIR="${VAL_SAVE_SUBDIR:-validation}"
STARDIST_EAGER_TEST_LOAD="${STARDIST_EAGER_TEST_LOAD:-0}"
NO_RESCALING="${NO_RESCALING:-0}"
VAL_SAVE_SUBDIR="${VAL_SAVE_SUBDIR:-validation}"
GEOM_CONFIG="${GEOM_CONFIG:-}"

if [[ "$NO_RESCALING" =~ ^(1|yes|true)$ ]]; then
  USE_GOAL_DIAMETER=0
  FINAL_HW=""
  SCALE_FACTOR=""
fi

echo "[CONFIG] NO_RESCALING=${NO_RESCALING} USE_GOAL_DIAMETER=${USE_GOAL_DIAMETER} FINAL_HW=${FINAL_HW:-none} SCALE_FACTOR=${SCALE_FACTOR:-none}"

STARDIST_GENERALIST_DIAMETER="${STARDIST_GENERALIST_DIAMETER:-22.0}"
STARDIST_CONDA_ENV="sdst_env"

PERCENTS_STR="${PERCENTS:-50 75 100}"
read -r -a PERCENTS <<< "$PERCENTS_STR"

CUSTOM_SCALE_TAG=""
if [[ -n "$SCALE_FACTOR" || -n "$FINAL_HW" ]]; then
  CUSTOM_SCALE_TAG="custom"
  if [[ -n "$SCALE_FACTOR" ]]; then
    CUSTOM_SCALE_TAG+="_sf_${SCALE_FACTOR//[^[:alnum:]]/_}"
  fi
  if [[ -n "$FINAL_HW" ]]; then
    CUSTOM_SCALE_TAG+="_hw_${FINAL_HW//[^[:alnum:]]/_}"
  fi
  PERCENTS=("custom")
elif [[ ! "$USE_GOAL_DIAMETER" =~ ^(1|yes|true)$ ]]; then
  PERCENTS=("noscale")
fi

run_one() {
  local pct="$1"

  local goal_diameter=""
  local run_tag="${pct}pct"
  if [[ -n "$CUSTOM_SCALE_TAG" ]]; then
    run_tag="$CUSTOM_SCALE_TAG"
  elif [[ "$USE_GOAL_DIAMETER" =~ ^(1|yes|true)$ ]]; then
    goal_diameter="$(awk -v b="$STARDIST_GENERALIST_DIAMETER" -v p="$pct" 'BEGIN { printf "%.4f", b * p / 100.0 }')"
  else
    run_tag="noscale"
  fi

  local model_dir="$MODEL_DIR/gen_swp/${SPLIT_TYPE}/${IMG_TYPE}/upd_gpu_stardist_${run_tag}"
  local output_dir="$OUTPUT_DIR/gen_swp/${SPLIT_TYPE}/${IMG_TYPE}/upd_gpu_stardist_${run_tag}"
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
    --total_memory "$TOTAL_MEMORY"
  )

  if [[ -n "$goal_diameter" ]]; then
    common_args+=(--goal_diameter "$goal_diameter")
  fi

  if [[ -n "$FINAL_HW" ]]; then
    common_args+=(--final_hw "$FINAL_HW")
  fi
  if [[ -n "$SCALE_FACTOR" ]]; then
    common_args+=(--scale_factor "$SCALE_FACTOR")
  fi
  if [[ "$NO_CHT" =~ ^(1|yes|true)$ ]]; then
    common_args+=(--no_cht)
  fi
  if [[ "$CROP_TO_CHT_BBOX" =~ ^(1|yes|true)$ ]]; then
    common_args+=(--crop_to_cht_bbox --cht_bbox_halo "$CHT_BBOX_HALO")
  fi
  if [[ "$SAVE_VAL_PREDS" =~ ^(1|yes|true)$ ]]; then
    common_args+=(--val_save_dir "$val_save_dir")
  fi
  if [[ "$STARDIST_EAGER_TEST_LOAD" =~ ^(1|yes|true)$ ]]; then
    common_args+=(--eager_test_load)
  fi
  if [[ -n "$GEOM_CONFIG" ]]; then
    common_args+=(--geom_config "$GEOM_CONFIG")
  fi

  echo "STARDIST_CONDA_ENV=$STARDIST_CONDA_ENV"
  echo "REPO_ROOT=$REPO_ROOT"
  declare -p cmd
  printf 'CMD: %q ' "${cmd[@]}"
  printf '\n'

  local cmd=(
    conda run -n "$STARDIST_CONDA_ENV" python
    "$REPO_ROOT/python/experiments/stardist/hybrid_train_stardist.py"
    "${common_args[@]}"
    --starting_stardist_model "${STARDIST_STARTING_MODEL:-2D_versatile_fluo}"
    --local_name "${STARDIST_LOCAL_NAME:-stardist_vers_fluo_finetune}"
  )

  echo "[RUN] model=stardist run_tag=$run_tag pct=$pct goal_diameter=${goal_diameter:-none}"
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
