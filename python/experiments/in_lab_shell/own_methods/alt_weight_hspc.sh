#!/usr/bin/env bash
#SBATCH --job-name=alt_weights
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
RECAP_SCRIPT="$REPO/python/experiments/training/recap_weight_maps.py"

KEYENCE_TQ_CONFIG="$REPO/python/experiments/training/configs/hspc/keyence/id_train_sweep/specs/t_quart_w_bce_fxn_hspc.json"
KEYENCE_TQ_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/keyence/three_quarter_hspc_aug_sweep_trainfxn/master_summary_training_fxn.csv"
KEYENCE_L_CONFIG="$REPO/python/experiments/training/configs/hspc/keyence/id_train_sweep/specs/linear_w_bce_fxn_hspc.json"
KEYENCE_L_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/keyence/linear_hspc_aug_sweep_trainfxn/master_summary_training_fxn.csv"

CHEMSCREEN_TQ_CONFIG="$REPO/python/experiments/training/configs/hspc/chem_screen/id_train_sweep/specs/t_quart_w_bce_fxn_hspc.json"
CHEMSCREEN_TQ_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/chem_screen/three_quarter_hspc_aug_sweep_trainfxn/master_summary_training_fxn.csv"
CHEMSCREEN_L_CONFIG="$REPO/python/experiments/training/configs/hspc/chem_screen/id_train_sweep/specs/linear_w_bce_fxn_hspc.json"
CHEMSCREEN_L_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/chem_screen/linear_hspc_aug_sweep_trainfxn/master_summary_training_fxn.csv"

COMBINED_TQ_CONFIG="$REPO/python/experiments/training/configs/hspc/combined/id_train_sweep/specs/t_quart_w_bce_fxn_hspc.json"
COMBINED_TQ_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/combined/three_quarter_hspc_aug_sweep_trainfxn/master_summary_training_fxn.csv"
COMBINED_L_CONFIG="$REPO/python/experiments/training/configs/hspc/combined/id_train_sweep/specs/linear_w_bce_fxn_hspc.json"
COMBINED_L_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/combined/linear_hspc_aug_sweep_trainfxn/master_summary_training_fxn.csv"

CONDA_ENV="zf_cht_cell_counter_test"

unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

cd "$SRC"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALT_VAL_WEIGHTMAP=three_quarter_root conda run -n "$CONDA_ENV" python "$RECAP_SCRIPT"

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$KEYENCE_TQ_CONFIG" \
  --summary_csv "$KEYENCE_TQ_SUMMARY" &
pid1=$!

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$CHEMSCREEN_TQ_CONFIG" \
  --summary_csv "$CHEMSCREEN_TQ_SUMMARY" &
pid2=$!

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$COMBINED_TQ_CONFIG" \
  --summary_csv "$COMBINED_TQ_SUMMARY" &
pid3=$!

wait "$pid1"
wait "$pid2"
wait "$pid3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALT_VAL_WEIGHTMAP=linear conda run -n "$CONDA_ENV" python "$RECAP_SCRIPT"

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$KEYENCE_L_CONFIG" \
  --summary_csv "$KEYENCE_L_SUMMARY" &
pid4=$!

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$CHEMSCREEN_L_CONFIG" \
  --summary_csv "$CHEMSCREEN_L_SUMMARY" &
pid5=$!

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$COMBINED_L_CONFIG" \
  --summary_csv "$COMBINED_L_SUMMARY" &
pid6=$!

wait "$pid4"
wait "$pid5"
wait "$pid6"
