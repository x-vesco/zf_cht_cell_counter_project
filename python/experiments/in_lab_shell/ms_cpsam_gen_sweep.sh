#!/usr/bin/env bash
set -euo pipefail

#SBATCH --job-name=ms_cpsam_sweep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Local runner (no SLURM) for:
#   2 models x N percents (default percents: 50 75 100)
#
# Usage:
#   bash ms_cpsam_gen_sweep.sh /path/to/dataset_root
#   IMG_DIR=/path/to/dataset_root sbatch ms_cpsam_gen_sweep.sh
# Required dataset layout under IMG_DIR:
#   train/  test/  validation/
#
# Common env knobs:
#   PERCENTS="50 75 100"
#   MAX_EPOCHS=500
#   EPOCH_INTERVAL=10
#   F_ONE_NONIMPROVE=50
#   RGB_TO_GREY=pick_red
#   FINAL_HW=
#   SCALE_FACTOR=
#   NO_CHT=0
#   DRY_RUN=0
#   PARALLEL_JOBS=1
#   IMG_TYPE=keyence
#   SAVE_VAL_PREDS=1
#   VAL_SAVE_SUBDIR=validation
#
# Model-specific knobs:
#   CELLPOSE_GENERALIST_DIAMETER=30.0
#   MICROSAM_GENERALIST_DIAMETER=30.0
#   CELLPOSE_GENERALIST_BATCH_SIZE=4
#   MICROSAM_GENERALIST_BATCH_SIZE=2
#   CELLPOSE_CONDA_ENV=tail_label
#   MICROSAM_CONDA_ENV=micro-sam_env
#   CELLPOSE_STARTING_MODEL=cpsam
#   MICROSAM_MODEL_TYPE=vit_b_lm
#   MICROSAM_IMG_DIR_NAME=microsam_imgs
#   MICROSAM_DISABLE_TB_IMAGES=1
#   MICROSAM_PRUNE_TB_EVENTS=1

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
RGB_TO_GREY="${RGB_TO_GREY:-pick_red}"
FINAL_HW="${FINAL_HW:-}"
SCALE_FACTOR="${SCALE_FACTOR:-}"
NO_CHT="${NO_CHT:-0}"
DRY_RUN="${DRY_RUN:-0}"
PARALLEL_JOBS="${PARALLEL_JOBS:-1}"
IMG_TYPE="${IMG_TYPE:-keyence}"
SAVE_VAL_PREDS="${SAVE_VAL_PREDS:-1}"
VAL_SAVE_SUBDIR="${VAL_SAVE_SUBDIR:-validation}"
GEOM_CONFIG="${GEOM_CONFIG:-}"

CELLPOSE_GENERALIST_DIAMETER="${CELLPOSE_GENERALIST_DIAMETER:-30.0}"
MICROSAM_GENERALIST_DIAMETER="${MICROSAM_GENERALIST_DIAMETER:-30.0}"

# NOTE: using '-' (not ':-') preserves explicit empty values.
CELLPOSE_CONDA_ENV="${CELLPOSE_CONDA_ENV-tail_label}"
MICROSAM_CONDA_ENV="${MICROSAM_CONDA_ENV-micro-sam_env}"

CELLPOSE_GENERALIST_BATCH_SIZE="${CELLPOSE_GENERALIST_BATCH_SIZE:-4}"
MICROSAM_GENERALIST_BATCH_SIZE="${MICROSAM_GENERALIST_BATCH_SIZE:-2}"

MICROSAM_DISABLE_TB_IMAGES="${MICROSAM_DISABLE_TB_IMAGES:-1}"
MICROSAM_PRUNE_TB_EVENTS="${MICROSAM_PRUNE_TB_EVENTS:-1}"

PERCENTS_STR="${PERCENTS:-50 75 100}"
read -r -a PERCENTS <<< "$PERCENTS_STR"
MODELS=(micro_sam cellpose_sam)

bool_true() {
  [[ "$1" =~ ^(1|yes|true)$ ]]
}

require_file() {
  local file_path="$1"
  if [[ ! -f "$file_path" ]]; then
    echo "[ERROR] Missing expected script: $file_path"
    exit 1
  fi
}

validate_inputs() {
  if [[ ! -d "$IMG_DIR" ]]; then
    echo "[ERROR] IMG_DIR does not exist: $IMG_DIR"
    exit 1
  fi

  for split in train test validation; do
    if [[ ! -d "$IMG_DIR/$split" ]]; then
      echo "[ERROR] Missing expected dataset split directory: $IMG_DIR/$split"
      exit 1
    fi
  done

  if ! [[ "$PARALLEL_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] PARALLEL_JOBS must be a positive integer. Got: $PARALLEL_JOBS"
    exit 1
  fi

  require_file "$REPO_ROOT/python/experiments/cellpose_sam/SAM_by_epoch.py"
  require_file "$REPO_ROOT/python/experiments/micro_sam/ms_train.py"

  if [[ -n "$CELLPOSE_CONDA_ENV$MICROSAM_CONDA_ENV" ]] && ! command -v conda >/dev/null 2>&1; then
    echo "[ERROR] Conda env requested but 'conda' command not found in PATH."
    exit 1
  fi
}

build_common_args() {
  local model="$1"
  local pct="$2"

  local base_diameter
  case "$model" in
    cellpose_sam) base_diameter="$CELLPOSE_GENERALIST_DIAMETER" ;;
    micro_sam)    base_diameter="$MICROSAM_GENERALIST_DIAMETER" ;;
    *)
      echo "[ERROR] Unknown model: $model"
      return 1
      ;;
  esac

  local goal_diameter
  goal_diameter="$(awk -v b="$base_diameter" -v p="$pct" 'BEGIN { printf "%.4f", b * p / 100.0 }')"

  local model_dir="$MODEL_DIR/TEST_gen_model_sweep/full_img/${IMG_TYPE}/${model}_${pct}pct"
  local output_dir="$OUTPUT_DIR/TEST_gen_model_sweep/full_img/${IMG_TYPE}/${model}_${pct}pct"
  local val_save_dir="$output_dir/${VAL_SAVE_SUBDIR}"
  mkdir -p "$model_dir" "$output_dir"

  local -a args=(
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
    args+=(--final_hw "$FINAL_HW")
  fi
  if [[ -n "$SCALE_FACTOR" ]]; then
    args+=(--scale_factor "$SCALE_FACTOR")
  fi
  if bool_true "$NO_CHT"; then
    args+=(--no_cht)
  fi
  if bool_true "$SAVE_VAL_PREDS"; then
    args+=(--val_save_dir "$val_save_dir")
  fi
  if [[ -n "$GEOM_CONFIG" ]]; then
    args+=(--geom_config "$GEOM_CONFIG")
  fi

  # Emit values for caller: goal_diameter model_dir output_dir val_save_dir args...
  printf '%s\n' "$goal_diameter"
  printf '%s\n' "$model_dir"
  printf '%s\n' "$output_dir"
  printf '%s\n' "$val_save_dir"
  printf '%s\n' "${args[@]}"
}

run_one() {
  local model="$1"
  local pct="$2"

  local batch_size conda_env
  case "$model" in
    cellpose_sam)
      batch_size="$CELLPOSE_GENERALIST_BATCH_SIZE"
      conda_env="$CELLPOSE_CONDA_ENV"
      ;;
    micro_sam)
      batch_size="$MICROSAM_GENERALIST_BATCH_SIZE"
      conda_env="$MICROSAM_CONDA_ENV"
      ;;
    *)
      echo "[ERROR] Unknown model: $model"
      return 1
      ;;
  esac

  mapfile -t common_built < <(build_common_args "$model" "$pct")
  local goal_diameter="${common_built[0]}"
  local -a common_args=("${common_built[@]:4}")

  local -a cmd=()
  if [[ "$model" == "cellpose_sam" ]]; then
    if [[ -n "$conda_env" ]]; then
      cmd=(conda run -n "$conda_env" python)
    else
      cmd=(python)
    fi
    cmd+=(
      "$REPO_ROOT/python/experiments/cellpose_sam/SAM_by_epoch.py"
      "${common_args[@]}"
      --starting_model "${CELLPOSE_STARTING_MODEL:-cpsam}"
      --batch_size "$batch_size"
    )
  else
    if [[ -n "$conda_env" ]]; then
      cmd=(conda run -n "$conda_env" python)
    else
      cmd=(python)
    fi
    cmd+=(
      "$REPO_ROOT/python/experiments/micro_sam/ms_train.py"
      "${common_args[@]}"
      --model_type "${MICROSAM_MODEL_TYPE:-vit_b_lm}"
      --img_dir_name "${MICROSAM_IMG_DIR_NAME:-microsam_imgs}"
      --batch_size "$batch_size"
    )

    if bool_true "$MICROSAM_DISABLE_TB_IMAGES"; then
      cmd+=(--disable_tensorboard_images)
    fi
    if bool_true "$MICROSAM_PRUNE_TB_EVENTS"; then
      cmd+=(--prune_tensorboard_events)
    fi
  fi

  echo "[RUN] model=$model pct=$pct goal_diameter=$goal_diameter"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[DRY_RUN] '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return 0
  fi

  "${cmd[@]}"
}

run_and_record() {
  local model="$1"
  local pct="$2"
  if run_one "$model" "$pct"; then
    echo "[OK] ${model}_${pct}pct"
    return 0
  fi

  local rc=$?
  echo "[FAIL] ${model}_${pct}pct (exit=$rc)"
  return "$rc"
}

run_sequential() {
  local fail_count=0
  for pct in "${PERCENTS[@]}"; do
    for model in "${MODELS[@]}"; do
      run_and_record "$model" "$pct" || fail_count=$((fail_count + 1))
    done
  done

  if (( fail_count > 0 )); then
    echo "[DONE] Completed with failures: $fail_count"
    return 1
  fi

  echo "[DONE] All runs completed successfully."
  return 0
}

run_parallel() {
  export -f bool_true build_common_args run_one run_and_record
  export IMG_DIR REPO_ROOT MODEL_DIR OUTPUT_DIR MAX_EPOCHS EPOCH_INTERVAL F_ONE_NONIMPROVE
  export RGB_TO_GREY FINAL_HW SCALE_FACTOR NO_CHT DRY_RUN IMG_TYPE SAVE_VAL_PREDS VAL_SAVE_SUBDIR
  export CELLPOSE_GENERALIST_DIAMETER MICROSAM_GENERALIST_DIAMETER
  export GEOM_CONFIG
  export CELLPOSE_GENERALIST_BATCH_SIZE MICROSAM_GENERALIST_BATCH_SIZE
  export CELLPOSE_CONDA_ENV MICROSAM_CONDA_ENV
  export CELLPOSE_STARTING_MODEL MICROSAM_MODEL_TYPE MICROSAM_IMG_DIR_NAME
  export MICROSAM_DISABLE_TB_IMAGES MICROSAM_PRUNE_TB_EVENTS

  local jobs_file
  jobs_file="$(mktemp)"
  for pct in "${PERCENTS[@]}"; do
    for model in "${MODELS[@]}"; do
      echo "$model $pct" >> "$jobs_file"
    done
  done

  while IFS= read -r line; do
    bash -lc "run_and_record $line" &
    while (( $(jobs -pr | wc -l) >= PARALLEL_JOBS )); do
      wait -n || true
    done
  done < "$jobs_file"

  rm -f "$jobs_file"
  wait || true

  echo "[INFO] Parallel mode completed. Check output above for any [FAIL] lines."
}

validate_inputs

if [[ "$PARALLEL_JOBS" == "1" ]]; then
  run_sequential
else
  run_parallel
fi
