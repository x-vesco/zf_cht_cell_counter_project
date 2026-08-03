#!/bin/bash
#SBATCH --job-name=gen_oom_swp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
: "${CSV_FILE:?Set CSV_FILE with columns STRATEGY,CONDA_ENV,RUN_JSON,INPUT_DIR,DATASET_NAME,INPUT_SCOPE}"
export COMPARISON="throughput"
export BATCH_SIZES="${BATCH_SIZES:-1,2,4,8,16,32,64}"
export WARMUP_RUNS="${WARMUP_RUNS:-0}"
export REPEAT_RUNS="${REPEAT_RUNS:-1}"
SCRIPT_DIR="$HOME/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/inference"

exec "$SCRIPT_DIR/benchmark_generalist_compute_template.sh"
