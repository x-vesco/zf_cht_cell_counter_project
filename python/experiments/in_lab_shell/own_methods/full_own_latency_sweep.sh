#!/usr/bin/env bash
#SBATCH --job-name=own_lat_full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
BASE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits"
SAVE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/gen_swp/inference/own_methods/full_pipeline_latency"
CONDA_ENV="zf_cht_cell_counter_test"
BATCH_SIZE="${BATCH_SIZE:-1}"

unset LD_LIBRARY_PATH
export PYTHONPATH="$SRC:${PYTHONPATH:-}"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

mkdir -p "$SAVE_DIR"
cd "$SRC"

for split in keyence chem_screen combined; do
    echo "Processing latency benchmark for $split"
    SPLIT_DIR="$BASE_DIR/$split/all_img_split/validation"
    SPLIT_SAVE_DIR="$SAVE_DIR/$split/batch_${BATCH_SIZE}"

    mkdir -p "$SPLIT_SAVE_DIR"

    conda run --no-capture-output -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.run_count \
        --img_dir "$SPLIT_DIR" \
        --img_type "$split" \
        --inf_dir "$SPLIT_SAVE_DIR" \
        --mode full \
        --batch_size "$BATCH_SIZE" \
        --benchmark_compute \
        --benchmark_name "${split}_full_pipeline_latency_b${BATCH_SIZE}" \
        --save_inst_npy

done

echo "Full own-model latency sweep complete. Output root: $SAVE_DIR"
