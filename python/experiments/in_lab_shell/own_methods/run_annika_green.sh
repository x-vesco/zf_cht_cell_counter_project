#!/usr/bin/env bash
#SBATCH --job-name=aug_lr_rgb_hspc_keyence
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

CONDA_ENV="zf_cht_cell_counter_test"

unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

conda run -n "$CONDA_ENV" run_count \
  --img_dir "$HOME/network/X/Labs/Blaser/staff/keyence imaging data/Annika/20260327_hgfa_SBtreatments/max_images" \
  --img_type keyence \
  --mode full \
  --inf_dir "$HOME/network/X/Labs/Blaser/staff/keyence imaging data/Annika/20260327_hgfa_SBtreatments/inference" \
  --batch_size 16 \
  --cht_rgb_to_grey_override pick_green \
  --hspc_rgb_to_grey_override pick_green \
  --cht_threshold_discount 0.50 \
  --hspc_threshold_discount 0.50


