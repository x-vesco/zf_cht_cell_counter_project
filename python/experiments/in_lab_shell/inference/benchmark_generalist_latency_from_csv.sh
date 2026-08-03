#!/bin/bash
#SBATCH --job-name=gen_single_img_lat
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

: "${CSV_FILE:?Set CSV_FILE with columns STRATEGY,CONDA_ENV,RUN_JSON,INPUT_DIR,DATASET_NAME,INPUT_SCOPE}"

export COMPARISON="main"
# This is a single-image latency sweep. BATCH_SIZES controls method-specific
# internal batching (for example Cellpose eval/patch batch or micro-SAM
# embedding/tile batch), not parallel images. For Cellpose-SAM, set
# CELLPOSE_SAM_INFERENCE_MODE=single_image for strict per-image runs or
# CELLPOSE_SAM_INFERENCE_MODE=batched to sweep outer image batching.
export ALLOW_CSV_BATCH_SIZES="${ALLOW_CSV_BATCH_SIZES:-1}"
export BATCH_SIZES="${BATCH_SIZES:-1}"
export WARMUP_RUNS="${WARMUP_RUNS:-0}"
export REPEAT_RUNS="${REPEAT_RUNS:-1}"

SCRIPT_DIR="$HOME/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/inference"
TEMPLATE="$SCRIPT_DIR/benchmark_generalist_compute_template.sh"

test -f "$TEMPLATE" || { echo "Missing template: $TEMPLATE" >&2; exit 1; }

exec bash "$TEMPLATE"
