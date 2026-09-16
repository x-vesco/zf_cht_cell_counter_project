#!/usr/bin/env bash
#SBATCH --job-name=val_ppl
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

PREPROCESSING_BACKEND="${PREPROCESSING_BACKEND:-cv2_roi_local}"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
RECAP_SCRIPT="$REPO/python/experiments/training/recap_weight_maps.py"
BASE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits"
SAVE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/gen_swp/inference/own_methods/full_pipeline/upd_${PREPROCESSING_BACKEND}"
CONDA_ENV="zf_cht_cell_counter_test"

unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

cd "$SRC"

for split in keyence chem_screen combined; do
    echo "Processing $split"
    SPLIT_DIR="$BASE_DIR/$split/all_img_split/validation"
    SPLIT_SAVE_DIR="$SAVE_DIR/$split"

    conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.run_count \
        --img_dir "$SPLIT_DIR" \
        --img_type "$split" \
        --inf_dir "$SPLIT_SAVE_DIR" \
        --batch_size 16 \
        --save_inst_npy \
        --compare_inst_seg \
        --save_inst_overlap \
        --compare_inst_full_gt_seg_dir "$SPLIT_DIR" \
        --cht_preprocessing_backend "$PREPROCESSING_BACKEND"

done
