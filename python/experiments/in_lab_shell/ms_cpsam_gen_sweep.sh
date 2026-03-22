#!/usr/bin/env bash
set -euo pipefail

# Minimal local runner (no SLURM) for:
# 2 models x 3 percent values by default = 6 runs
#
# Usage:
#   bash run_generalist_goal_diameter_sweep_local.sh /path/to/dataset_root
#
# Optional env vars:
#   PERCENTS="50 75 100"                  # percent sweep values
#   CELLPOSE_GENERALIST_DIAMETER=30       # 100% baseline for cellpose_sam
#   MICROSAM_GENERALIST_DIAMETER=30       # 100% baseline for micro_sam
#   MAX_EPOCHS=500 EPOCH_INTERVAL=10
#   F_ONE_NONIMPROVE=50
#   RGB_TO_GREY=pick_red FINAL_HW= SCALE_FACTOR= NO_CHT=0
#   DRY_RUN=1                             # print commands only
#   PARALLEL_JOBS=1                       # >1 runs combinations in parallel
#   CELLPOSE_CONDA_ENV=env_a
#   MICROSAM_CONDA_ENV=env_b
#   CELLPOSE_GENERALIST_BATCH_SIZE=4
#   MICROSAM_GENERALIST_BATCH_SIZE=2
#   IMG_TYPE=keyence

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <img_dir_with_train_test_validation>"
  exit 1
fi

IMG_DIR="$(realpath "$1")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
MODEL_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models"
OUTPUT_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output"

if [[ ! -d "$IMG_DIR" ]]; then
  echo "[ERROR] IMG_DIR does not exist: $IMG_DIR"
  exit 1
fi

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

CELLPOSE_GENERALIST_DIAMETER="${CELLPOSE_GENERALIST_DIAMETER:-30.0}"
MICROSAM_GENERALIST_DIAMETER="${MICROSAM_GENERALIST_DIAMETER:-30.0}"

CELLPOSE_CONDA_ENV="${CELLPOSE_CONDA_ENV:-tail_label}"
MICROSAM_CONDA_ENV="${MICROSAM_CONDA_ENV:-micro-sam_env}"

CELLPOSE_GENERALIST_BATCH_SIZE="${CELLPOSE_GENERALIST_BATCH_SIZE:-4}"
MICROSAM_GENERALIST_BATCH_SIZE="${MICROSAM_GENERALIST_BATCH_SIZE:-2}"

MICROSAM_DISABLE_TB_IMAGES="${MICROSAM_DISABLE_TB_IMAGES:-1}"
MICROSAM_PRUNE_TB_EVENTS="${MICROSAM_PRUNE_TB_EVENTS:-1}"

PERCENTS_STR="${PERCENTS:-50 75 100}"
read -r -a PERCENTS <<< "$PERCENTS_STR"

MODELS=(cellpose_sam micro_sam)

if ! [[ "$PARALLEL_JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "[ERROR] PARALLEL_JOBS must be a positive integer. Got: $PARALLEL_JOBS"
  exit 1
fi

for py in \
  "$REPO_ROOT/python/experiments/cellpose_sam/SAM_by_epoch.py" \
  "$REPO_ROOT/python/experiments/micro_sam/ms_train.py"
do
  if [[ ! -f "$py" ]]; then
    echo "[ERROR] Missing expected script: $py"
    exit 1
  fi
done

if [[ -n "${CELLPOSE_CONDA_ENV}${MICROSAM_CONDA_ENV}" ]] && ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] Conda env requested but 'conda' command not found in PATH."
  exit 1
fi

run_one() {
  local model="$1"
  local pct="$2"

  local base_diameter=""
  local batch_size=""
  local conda_env=""
  local cmd=()

  case "$model" in
    cellpose_sam)
      base_diameter="$CELLPOSE_GENERALIST_DIAMETER"
      batch_size="$CELLPOSE_GENERALIST_BATCH_SIZE"
      conda_env="$CELLPOSE_CONDA_ENV"
      ;;
    micro_sam)
      base_diameter="$MICROSAM_GENERALIST_DIAMETER"
      batch_size="$MICROSAM_GENERALIST_BATCH_SIZE"
      conda_env="$MICROSAM_CONDA_ENV"
      ;;
    *)
      echo "[ERROR] Unknown model: $model"
      return 1
      ;;
  esac

  local goal_diameter
  goal_diameter="$(awk -v b="$base_diameter" -v p="$pct" 'BEGIN { printf "%.4f", b * p / 100.0 }')"

  local model_dir="$MODEL_DIR/gen_model_sweep/full_img/${IMG_TYPE}/${model}_${pct}pct"
  local output_dir="$OUTPUT_DIR/gen_model_sweep/full_img/${IMG_TYPE}/${model}_${pct}pct"
  mkdir -p "$model_dir" "$output_dir"

  local common_args=(
    --img_dir "$IMG_DIR"
    --model_dir "$model_dir"
    --output_dir "$output_dir"
    --max_epochs "$MAX_EPOCHS"
    --epoch_interval "$EPOCH_INTERVAL"
    --rgb_to_grey "$RGB_TO_GREY"
    --goal_diameter "$goal_diameter"
  )

  if [[ -n "$F_ONE_NONIMPROVE" ]]; then
    common_args+=(--f_one_nonimprove "$F_ONE_NONIMPROVE")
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

  case "$model" in
    cellpose_sam)
      if [[ -n "$conda_env" ]]; then
        cmd=(
          conda run -n "$conda_env" python
          "$REPO_ROOT/python/experiments/cellpose_sam/SAM_by_epoch.py"
          "${common_args[@]}"
          --starting_model "${CELLPOSE_STARTING_MODEL:-cpsam}"
          --batch_size "$batch_size"
        )
      else
        cmd=(
          python
          "$REPO_ROOT/python/experiments/cellpose_sam/SAM_by_epoch.py"
          "${common_args[@]}"
          --starting_model "${CELLPOSE_STARTING_MODEL:-cpsam}"
          --batch_size "$batch_size"
        )
      fi
      ;;
    micro_sam)
      if [[ -n "$conda_env" ]]; then
        cmd=(
          conda run -n "$conda_env" python
          "$REPO_ROOT/python/experiments/micro_sam/ms_train.py"
          "${common_args[@]}"
          --model_type "${MICROSAM_MODEL_TYPE:-vit_b_lm}"
          --img_dir_name "${MICROSAM_IMG_DIR_NAME:-microsam_imgs}"
          --batch_size "$batch_size"
        )
      else
        cmd=(
          python
          "$REPO_ROOT/python/experiments/micro_sam/ms_train.py"
          "${common_args[@]}"
          --model_type "${MICROSAM_MODEL_TYPE:-vit_b_lm}"
          --img_dir_name "${MICROSAM_IMG_DIR_NAME:-microsam_imgs}"
          --batch_size "$batch_size"
        )
      fi

      if [[ "$MICROSAM_DISABLE_TB_IMAGES" =~ ^(1|yes|true)$ ]]; then
        cmd+=(--disable_tensorboard_images)
      fi

      if [[ "$MICROSAM_PRUNE_TB_EVENTS" =~ ^(1|yes|true)$ ]]; then
        cmd+=(--prune_tensorboard_events)
      fi
      ;;
  esac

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
  else
    local rc=$?
    echo "[FAIL] ${model}_${pct}pct (exit=$rc)"
    return "$rc"
  fi
}

FAIL_COUNT=0

if [[ "$PARALLEL_JOBS" == "1" ]]; then
  for model in "${MODELS[@]}"; do
    for pct in "${PERCENTS[@]}"; do
      run_and_record "$model" "$pct" || FAIL_COUNT=$((FAIL_COUNT + 1))
    done
  done
else
  export -f run_one run_and_record
  export IMG_DIR REPO_ROOT MODEL_DIR OUTPUT_DIR
  export MAX_EPOCHS EPOCH_INTERVAL F_ONE_NONIMPROVE RGB_TO_GREY FINAL_HW SCALE_FACTOR NO_CHT DRY_RUN IMG_TYPE
  export CELLPOSE_GENERALIST_DIAMETER MICROSAM_GENERALIST_DIAMETER
  export CELLPOSE_GENERALIST_BATCH_SIZE MICROSAM_GENERALIST_BATCH_SIZE
  export CELLPOSE_STARTING_MODEL MICROSAM_MODEL_TYPE MICROSAM_IMG_DIR_NAME
  export MICROSAM_DISABLE_TB_IMAGES MICROSAM_PRUNE_TB_EVENTS
  export CELLPOSE_CONDA_ENV MICROSAM_CONDA_ENV

  jobs_file="$(mktemp)"
  for model in "${MODELS[@]}"; do
    for pct in "${PERCENTS[@]}"; do
      echo "$model $pct" >> "$jobs_file"
    done
  done

  while read -r model pct; do
    bash -lc "run_and_record '$model' '$pct'" &
    while (( $(jobs -pr | wc -l) >= PARALLEL_JOBS )); do
      wait -n || true
    done
  done < "$jobs_file"

  rm -f "$jobs_file"
  wait || true

  echo "[INFO] Parallel mode completed. Check output above for any [FAIL] lines."
  exit 0
fi

if (( FAIL_COUNT > 0 )); then
  echo "[DONE] Completed with failures: $FAIL_COUNT"
  exit 1
fi

echo "[DONE] All runs completed successfully."
