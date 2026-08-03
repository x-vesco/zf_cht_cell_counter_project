#!/usr/bin/env bash
#SBATCH --job-name=cht_gpu_retrain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

CONDA_ENV="zf_cht_cell_counter_test"
REPO="$HOME/xavier_workspace/zf_cht_cell_counter_project"

mkdir -p logs

unset LD_LIBRARY_PATH
cd "$REPO"

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$REPO/python/experiments/training/configs/cht/chem_screen/chem_screen_cht_gpu_retrain_combo_007.json" \
  --summary_csv "$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/cht_training/chem_screen_gpu_usage_retrain/sweep_summary.csv"

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "$REPO/python/experiments/training/configs/cht/keyence/keyence_cht_gpu_retrain_combo_008.json" \
  --summary_csv "$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_sweep/cht_training/keyence_gpu_usage_retrain/sweep_summary.csv"
