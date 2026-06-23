#!/bin/bash
#SBATCH --job-name=gen_compute
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# CSV mode (recommended): CSV_FILE must have header
# STRATEGY,CONDA_ENV,RUN_JSON,INPUT_DIR,DATASET_NAME,INPUT_SCOPE
# Then submit one of the dedicated wrappers:
#   CSV_FILE=/path/to/generalist_benchmarks.csv sbatch benchmark_generalist_latency_from_csv.sh
#   CSV_FILE=/path/to/generalist_benchmarks.csv sbatch benchmark_generalist_oom_sweep_from_csv.sh
#
# Single-row mode is still supported by exporting STRATEGY/CONDA_ENV/RUN_JSON/
# INPUT_DIR/DATASET_NAME/INPUT_SCOPE directly before sbatch.

set -euo pipefail

COMPARISON="${COMPARISON:-both}"
BATCH_SIZES="${BATCH_SIZES:-1,2,4,8,16,32,64}"
WARMUP_RUNS="${WARMUP_RUNS:-0}"
REPEAT_RUNS="${REPEAT_RUNS:-1}"
CHECKPOINT="${CHECKPOINT:-best}"
REPO_DIR="${REPO_DIR:-$HOME/xavier_workspace/cellpose_r_modeling}"
PY_FILE="$REPO_DIR/python/experiments/benchmark_comp/compute_benchmark_runs.py"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/compute_benchmarks}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$LOG_DIR" "$BASE_OUTPUT_DIR"

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

test -f "$PY_FILE" || { echo "Missing benchmark driver: $PY_FILE" >&2; exit 1; }

_expand_path() {
  local raw="$1"
  eval "printf '%s' \"$raw\""
}

_set_stardist_gpu_limit_if_needed() {
  local strategy="$1"
  if [[ "$strategy" != "stardist" ]]; then
    unset STARDIST_GPU_MEMORY_LIMIT_MB || true
    return 0
  fi
  local total_mib
  total_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  if [[ -z "$total_mib" ]]; then
    echo "[WARN] Could not query GPU memory for StarDist; leaving STARDIST_GPU_MEMORY_LIMIT_MB unset." >&2
    unset STARDIST_GPU_MEMORY_LIMIT_MB || true
    return 0
  fi
  export STARDIST_GPU_MEMORY_LIMIT_MB="$(( total_mib * 8 / 10 ))"
  echo "[INFO] StarDist GPU memory limit set to ${STARDIST_GPU_MEMORY_LIMIT_MB} MB (80% of ${total_mib} MB)."
}

_run_one_row() {
  local strategy="$1"
  local conda_env="$2"
  local run_json="$3"
  local input_dir="$4"
  local dataset_name="$5"
  local input_scope="$6"

  strategy="$(_expand_path "$strategy")"
  conda_env="$(_expand_path "$conda_env")"
  run_json="$(_expand_path "$run_json")"
  input_dir="$(_expand_path "$input_dir")"
  dataset_name="$(_expand_path "$dataset_name")"
  input_scope="$(_expand_path "$input_scope")"

  if [[ -z "$strategy" || "$strategy" == \#* ]]; then
    return 0
  fi

  local output_dir="${OUTPUT_DIR:-$BASE_OUTPUT_DIR/${strategy}/${dataset_name}/${input_scope}/${COMPARISON}}"
  mkdir -p "$output_dir"

  echo "[INFO] strategy=${strategy} dataset=${dataset_name} scope=${input_scope} comparison=${COMPARISON}"
  echo "[INFO] input_dir=${input_dir}"
  echo "[INFO] output_dir=${output_dir}"

  _set_stardist_gpu_limit_if_needed "$strategy"

  if ! conda run -n "$conda_env" python "$PY_FILE" \
    --strategy "$strategy" \
    --run_json "$run_json" \
    --input_dir "$input_dir" \
    --output_dir "$output_dir" \
    --dataset_name "$dataset_name" \
    --input_scope "$input_scope" \
    --comparison "$COMPARISON" \
    --batch_sizes "$BATCH_SIZES" \
    --checkpoint "$CHECKPOINT" \
    --warmup_runs "$WARMUP_RUNS" \
    --repeat_runs "$REPEAT_RUNS"; then
    echo "[WARN] benchmark failed; skipping row: strategy=${strategy}, dataset=${dataset_name}, scope=${input_scope}" >&2
    return 0
  fi
}

if [[ -n "${CSV_FILE:-}" ]]; then
  CSV_FILE="$(_expand_path "$CSV_FILE")"
  echo "[INFO] running CSV benchmark plan: $CSV_FILE"
  tail -n +2 "$CSV_FILE" | while IFS=, read -r STRATEGY CONDA_ENV RUN_JSON INPUT_DIR DATASET_NAME INPUT_SCOPE _REST; do
    _run_one_row "$STRATEGY" "$CONDA_ENV" "$RUN_JSON" "$INPUT_DIR" "$DATASET_NAME" "$INPUT_SCOPE"
  done
else
  _run_one_row \
    "${STRATEGY:?Set STRATEGY or CSV_FILE}" \
    "${CONDA_ENV:?Set CONDA_ENV or CSV_FILE}" \
    "${RUN_JSON:?Set RUN_JSON or CSV_FILE}" \
    "${INPUT_DIR:?Set INPUT_DIR or CSV_FILE}" \
    "${DATASET_NAME:?Set DATASET_NAME or CSV_FILE}" \
    "${INPUT_SCOPE:-patches}"
fi
