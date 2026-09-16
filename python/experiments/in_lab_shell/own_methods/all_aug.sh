#!/usr/bin/env bash
#SBATCH --job-name=all_aug
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"
REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
RECAP_SCRIPT="$REPO/python/experiments/training/recap_weight_maps.py"

KEYENCE_AUG_CONFIG="$REPO/python/experiments/training/configs/hspc/keyence/id_sweep_train/specs/aug_rgb_sweep.json"
KEYENCE_AUG_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/keyence/updated_hspc_aug_sweep/master_summary_training_fxn.csv"

CHEMSCREEN_AUG_CONFIG="$REPO/python/experiments/training/configs/hspc/chem_screen/id_sweep_train/specs/aug_rgb_sweep.json"
CHEMSCREEN_AUG_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/chem_screen/updated_hspc_aug_sweep/master_summary_training_fxn.csv"

COMBINED_AUG_CONFIG="$REPO/python/experiments/training/configs/hspc/combined/id_sweep_train/specs/aug_rgb_sweep.json"
COMBINED_AUG_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/combined/updated_hspc_aug_sweep/master_summary_training_fxn.csv"

CHEMSCREEN_ALT_CONFIG="$REPO/python/experiments/training/configs/hspc/chem_screen/id_sweep_train/specs/other_fxn_hspc.json"
CHEMSCREEN_ALT_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/chem_screen/updated_hspc_aug_sweep_other_train_fxn/master_summary_training_fxn.csv"

COMBINED_ALT_CONFIG="$REPO/python/experiments/training/configs/hspc/combined/id_sweep_train/specs/other_fxn_hspc.json"
COMBINED_ALT_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/combined/updated_hspc_aug_sweep_other_train_fxn/master_summary_training_fxn.csv"

CHEMSCREEN_WGT_CONFIG="$REPO/python/experiments/training/configs/hspc/chem_screen/id_sweep_train/specs/weighted_bce_fxn_hspc.json"
CHEMSCREEN_WGT_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/chem_screen/updated_hspc_aug_sweep_trainfxn/master_summary_training_fxn.csv"

COMBINED_WGT_CONFIG="$REPO/python/experiments/training/configs/hspc/combined/id_sweep_train/specs/weighted_bce_fxn_hspc.json"
COMBINED_WGT_SUMMARY="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/models/own_lab_sweep/combined/updated_hspc_aug_sweep_trainfxn/master_summary_training_fxn.csv"

CONDA_ENV="zf_cht_cell_counter_test"

unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

cd "$SRC"

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits --config "$KEYENCE_AUG_CONFIG" --summary_csv "$KEYENCE_AUG_SUMMARY" & pid1=$!
conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits --config "$CHEMSCREEN_AUG_CONFIG" --summary_csv "$CHEMSCREEN_AUG_SUMMARY" & pid2=$!
conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits --config "$COMBINED_AUG_CONFIG" --summary_csv "$COMBINED_AUG_SUMMARY" & pid3=$!
conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits --config "$CHEMSCREEN_ALT_CONFIG" --summary_csv "$CHEMSCREEN_ALT_SUMMARY" & pid4=$!
conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits --config "$COMBINED_ALT_CONFIG" --summary_csv "$COMBINED_ALT_SUMMARY" & pid5=$!
conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits --config "$CHEMSCREEN_WGT_CONFIG" --summary_csv "$CHEMSCREEN_WGT_SUMMARY" & pid6=$!
conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits --config "$COMBINED_WGT_CONFIG" --summary_csv "$COMBINED_WGT_SUMMARY" & pid7=$!

wait "$pid1" "$pid2" "$pid3" "$pid4" "$pid5" "$pid6" "$pid7"
