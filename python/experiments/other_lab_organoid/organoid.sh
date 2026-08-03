#!/bin/bash
#SBATCH --job-name=ogn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail

INPUT_PATH="${1:-}"
OUTPUT_DIR="${2:-}"

if [[ -z "${INPUT_PATH}" || -z "${OUTPUT_DIR}" ]]; then
  echo "Usage: sbatch run_cpsam_3d_nd2.sbatch <nd2_path_or_input_dir> <output_dir>"
  exit 1
fi

mkdir -p logs

SCRIPT_DIR="$HOME/xavier_workspace/zf_cht_cell_counter_project/python/experiments/other_lab_organoid"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PY_SCRIPT="${SCRIPT_DIR}/organoid_cli.py"
CONDA_ENV="tail_label"

ARGS=(
  --output_dir "${OUTPUT_DIR}"
  --channels 4
  --flow_thresholds 0.4 0.8
  --cellprob_thresholds 0.0 -0.5
  --niters 200
  --normalize_modes true false
  --gpu
  --anisotropy auto
  --batch_size "${CELLPOSE_BATCH_SIZE:-32}"
  --save_raw
  --make_previews
)

if [[ -d "${INPUT_PATH}" ]]; then
  ARGS+=(--input_dir "${INPUT_PATH}")
elif [[ -f "${INPUT_PATH}" ]]; then
  ARGS+=(--nd2_path "${INPUT_PATH}")
else
  echo "Input must be an existing directory or file: ${INPUT_PATH}"
  exit 1
fi

echo "Repo root: ${REPO_ROOT}"
echo "Python script: ${PY_SCRIPT}"
echo "Conda env: ${CONDA_ENV}"
echo "Running: conda run -n ${CONDA_ENV} python ${PY_SCRIPT} ${ARGS[*]}"

conda run -n "${CONDA_ENV}" python "${PY_SCRIPT}" "${ARGS[@]}"
