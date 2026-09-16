#!/usr/bin/env bash
#SBATCH --job-name=aug_lr_rgb_hspc_keyence
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
## NOTE: SLURM opens --output/--error paths before the script runs.
## Using a non-existent directory here (e.g. logs/) will fail at submit time.
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
COMB_CONFIG="$REPO/python/experiments/training/configs/hspc/combined/id_sweep_train/specs/TEST_combined_hspc.py"
COMB_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/TESTING_hspc_aug_rgb_sweep/keyence/master_summary_wm.csv"

unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

cd "$SRC"

conda run -n "$CONDA_ENV" ZF_DEBUG_WEIGHTMAP=1 ZF_REQUIRE_HSPC_WEIGHTMAP=1 ZF_DEBUG_WEIGHTMAP_MAX=12 python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$KEYENCE_CONFIG" \
  --summary_csv "$KEYENCE_SUMMARY"

