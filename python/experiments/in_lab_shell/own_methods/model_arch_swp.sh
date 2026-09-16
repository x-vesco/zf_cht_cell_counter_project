#!/usr/bin/env bash
#SBATCH --job-name=model_arch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

CONDA_ENV="zf_cht_cell_counter_test"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
BASE_DIR="${BASE_DIR:-${HOME}/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images}"
CONFIG_DIR="${CONFIG_DIR:-${REPO_DIR}/python/experiments/training/configs}"
SUMMARY_DIR="${SUMMARY_DIR:-${BASE_DIR}/output/own_lab_sweep/architecture_eval/initial_hparams}"

CONFIG_RELS=(
  hspc/keyence/keyence_hspc_arch_eval
  cht/keyence/keyence_cht_arch_eval
  hspc/chem_screen/chem_screen_hspc_arch_eval
  cht/chem_screen/chem_screen_cht_arch_eval
  hspc/combined/combined_hspc_arch_eval
)

CONFIG_REL="${CONFIG_RELS[${SLURM_ARRAY_TASK_ID}]}"
CONFIG_NAME="$(basename "${CONFIG_REL}")"
CONFIG_PATH="${CONFIG_DIR}/${CONFIG_REL}.json"
SUMMARY_CSV="${SUMMARY_DIR}/${CONFIG_NAME}_summary.csv"

mkdir -p "${SUMMARY_DIR}"
cd "${REPO_DIR}"
export PYTHONPATH="$(dirname "${REPO_DIR}")/zf_cht_cell_counter/src:${PYTHONPATH:-}"

echo "[$(date --iso-8601=seconds)] Starting ${CONFIG_NAME}"
echo "Config: ${CONFIG_PATH}"
echo "Summary: ${SUMMARY_CSV}"

conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
  --config "${CONFIG_PATH}" \
  --summary_csv "${SUMMARY_CSV}"

echo "[$(date --iso-8601=seconds)] Finished ${CONFIG_NAME}"
