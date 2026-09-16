#!/usr/bin/env bash
#SBATCH --job-name=val_ppl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

export ZF_DISABLE_NVML=1
LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
CONDA_ENV="zf_cht_cell_counter_test"

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config $HOME/xavier_workspace/zf_cht_cell_counter_project/python/experiments/training/configs/cht/chem_screen/cs_cutoff.json \
  --summary_csv $HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/cht_training/chem_screen_cutoff_sweep_from_scratch/cs_cutoff_results.csv
