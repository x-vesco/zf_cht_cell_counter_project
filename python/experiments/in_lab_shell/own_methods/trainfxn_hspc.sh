#!/usr/bin/env bash
#SBATCH --job-name=train_fxn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
KEYENCE_OWNFXN_CONFIG="$REPO/python/experiments/training/configs/hspc/keyence/id_train_sweep/specs/weighted_bce_fxn_hspc.json"
KEYENCE_OWNFXN_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/keyence/updated_hspc_aug_sweep_trainfxn/master_summary_training_fxn.csv"
KEYENCE_OTHERFXN_CONFIG="$REPO/python/experiments/training/configs/hspc/keyence/id_train_sweep/specs/other_fxn_hspc.json"
KEYENCE_OTHERFXN_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/keyence/updated_hspc_aug_sweep_other_train_fxn/master_other_fxn_hspc.csv"

CONDA_ENV="zf_cht_cell_counter_test"

unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

cd "$SRC"

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$KEYENCE_OWNFXN_CONFIG" \
  --summary_csv "$KEYENCE_OWNFXN_SUMMARY" &
pid1=$!

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$KEYENCE_OTHERFXN_CONFIG" \
  --summary_csv "$KEYENCE_OTHERFXN_SUMMARY" &
pid2=$!

wait "$pid1"
wait "$pid2"
