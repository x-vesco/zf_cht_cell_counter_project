#!/bin/bash
#SBATCH --job-name=cs_sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# Usage:
#   sbatch python/experiments/in_lab_shell/keyence_hspc_sweep_3up.sbatch
# Optional overrides:
#   sbatch --export=ALL,SPEC_DIR=/path/to/specs,MAX_PARALLEL=3,SUMMARY_DIR=/path/to/summaries \
#     python/experiments/in_lab_shell/keyence_hspc_sweep_3up.sbatch

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SPEC_DIR="${SPEC_DIR:-$REPO_DIR/python/experiments/training/configs/hspc/chem_screen/id_sweep_train/specs}"
SUMMARY_DIR="${SUMMARY_DIR:-$REPO_DIR/python/experiments/output/own_lab_sweep/chem_screen/chem_screen_sweep_summaries}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
CONDA_ENV="zf_cht_cell_counter_test"

mkdir -p "$SUMMARY_DIR" "$REPO_DIR/logs"
cd "$REPO_DIR"

# If needed, uncomment and adapt your environment activation.
# source ~/.bashrc
# conda activate your-env-name

export PYTHONPATH="$(dirname "$REPO_DIR")/zf_cht_cell_counter/src:${PYTHONPATH:-}"

mapfile -t SPECS < <(find "$SPEC_DIR" -maxdepth 1 -type f -name '*.json' | sort)
if [[ ${#SPECS[@]} -eq 0 ]]; then
  echo "No spec JSON files found in: $SPEC_DIR"
  exit 1
fi

echo "Found ${#SPECS[@]} specs. Running up to ${MAX_PARALLEL} at once."

run_one_spec () {
  local spec_path="$1"
  local spec_name
  spec_name="$(basename "$spec_path" .json)"
  local summary_csv="$SUMMARY_DIR/${spec_name}_summary.csv"

  echo "[START] $spec_name"
  conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
    --config "$spec_path" \
    --summary_csv "$summary_csv"
  echo "[DONE ] $spec_name"
}

active=0
for spec in "${SPECS[@]}"; do
  run_one_spec "$spec" &
  ((active+=1))

  if (( active >= MAX_PARALLEL )); then
    wait -n
    ((active-=1))
  fi
done

wait

echo "All specs completed. Summaries are in: $SUMMARY_DIR"
