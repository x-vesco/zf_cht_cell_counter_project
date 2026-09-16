#!/usr/bin/env bash
#SBATCH --job-name=aug_b_hspc
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
## NOTE: SLURM opens --output/--error paths before the script runs.
## Using a non-existent directory here (e.g. logs/) will fail at submit time.
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
KEYENCE_CONFIG="$REPO/python/experiments/training/configs/hspc/keyence/id_train_sweep/specs/aug_rgb_sweep.json"
CHEMSCREEN_CONFIG="$REPO/python/experiments/training/configs/hspc/chem_screen/id_train_sweep/specs/aug_rgb_sweep.json"
KEYENCE_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/keyence/updated_hspc_aug_sweep/master_summary_wm.csv"
CHEMSCREEN_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/updated_hspc_aug_rgb_sweep/chem_screen/master_summary_wm.csv"
CONDA_ENV="zf_cht_cell_counter_test"

unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

cd "$SRC"

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$KEYENCE_CONFIG" \
  --summary_csv "$KEYENCE_SUMMARY"

#
# conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
#   --config "$CHEMSCREEN_CONFIG" \
#   --summary_csv "$CHEMSCREEN_SUMMARY"
