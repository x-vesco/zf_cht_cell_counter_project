#!/usr/bin/env bash
#SBATCH --job-name=tr_sp0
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

CONDA_ENV="zf_cht_cell_counter_test"

unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

JSON=/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/wo_untreat_treatment_sweep_config_gpu0.json
CSV=/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/chem_screen/treatment_untreat_comb_sweep/gpu0_summary.csv
cd "$SRC"
python -m zf_cht_cell_counter.cli.sweep_train_splits   --config $JSON --summary_csv $CSV

