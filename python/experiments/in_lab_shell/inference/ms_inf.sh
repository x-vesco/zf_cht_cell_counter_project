#!/bin/bash
#SBATCH --job-name=ms_inf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail

export CONDA_ENV="micro-sam_env"
export NO_CHT=1
BASE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images"
export SPLIT="test"

# Number of worker processes to shard parameter combinations.
# Set at submit-time, e.g. NUM_WORKERS=4 sbatch ms_inf.sh
NUM_WORKERS="${NUM_WORKERS:-2}"
MAX_COMBOS_PER_MODE="${MAX_COMBOS_PER_MODE:-}"

PY_FILE="$HOME/xavier_workspace/zf_cht_cell_counter_project/python/experiments/micro_sam/sweep_ms_inference.py"
MODE="ais"

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

conda run -n "$CONDA_ENV" python -c "import sys; print(sys.executable); print(sys.version)"
test -f "$PY_FILE" && echo "PY_FILE exists" || echo "PY_FILE missing: $PY_FILE"

echo "NUM_WORKERS=${NUM_WORKERS}"

run_worker() {
  local img_type="$1"
  local input_dir="$2"
  local output_dir="$3"
  local rank="$4"

  local cmd=(
    conda run -n "$CONDA_ENV" python "$PY_FILE"
    --input_dir "$input_dir"
    --split "$SPLIT"
    --output_dir "$output_dir"
    --mode "$MODE"
    --num_workers "$NUM_WORKERS"
    --worker_rank "$rank"
    --resume
    --no_cht "$NO_CHT"
  )

  if [[ -n "$MAX_COMBOS_PER_MODE" ]]; then
    cmd+=(--max_combos_per_mode "$MAX_COMBOS_PER_MODE")
  fi

  echo "[${img_type}] launching worker rank=${rank}/${NUM_WORKERS}"
  "${cmd[@]}"
}

run_img_type() {
  local IMG_TYPE="$1"
  local PREPROC_TYPE
  local INPUT_DIR
  local OUTPUT_DIR
  local pids=()
  local fail=0

  if [[ "$IMG_TYPE" == "keyence" ]]; then
      PREPROC_TYPE="all_img_split"
  elif [[ "$IMG_TYPE" == "chem_screen" ]]; then
      PREPROC_TYPE="crop_by_cht"
  else
      echo "Unknown IMG_TYPE: ${IMG_TYPE}"
      exit 1
  fi

  echo "PREPROC_TYPE=${PREPROC_TYPE}"

  INPUT_DIR="$BASE_DIR/shared_splits/${IMG_TYPE}/${PREPROC_TYPE}"
  OUTPUT_DIR="$BASE_DIR/gen_swp/inference/micro_sam/${IMG_TYPE}"

  mkdir -p "$OUTPUT_DIR"

  echo "Running ${IMG_TYPE}"
  echo "INPUT_DIR=${INPUT_DIR}"
  echo "OUTPUT_DIR=${OUTPUT_DIR}"

  for ((rank=0; rank<NUM_WORKERS; rank++)); do
    (
      run_worker "$IMG_TYPE" "$INPUT_DIR" "$OUTPUT_DIR" "$rank"
    ) >"$OUTPUT_DIR/worker_${rank}.log" 2>&1 &
    pids+=("$!")
  done

  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done

  if [[ "$fail" -ne 0 ]]; then
    echo "One or more workers failed for ${IMG_TYPE}."
    exit 1
  fi

  echo "All workers completed for ${IMG_TYPE}."
}

run_img_type "chem_screen"

echo "micro-sam sweep finished for chem_screen."
