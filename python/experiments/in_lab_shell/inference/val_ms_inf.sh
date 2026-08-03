#!/bin/bash
#SBATCH --job-name=ms_inf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu
set -euo pipefail

export NO_CHT=1
BASE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images"
export SPLIT="validation"
export CONDA_ENV="micro-sam_env"

PY_FILE="$HOME/xavier_workspace/zf_cht_cell_counter_project/python/experiments/micro_sam/sweep_ms_inference.py"
MODE="ais"
LOG_DIR="$PWD/logs"

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

conda run -n "$CONDA_ENV" python -c "import sys; print(sys.executable); print(sys.version)"
test -f "$PY_FILE" && echo "PY_FILE exists" || { echo "PY_FILE missing: $PY_FILE"; exit 1; }

CS_INPUT_DIR="$BASE_DIR/shared_splits/chem_screen/crop_by_cht"
CS_OUTPUT_DIR="$BASE_DIR/gen_swp/inference/micro_sam/chem_screen"
K_INPUT_DIR="$BASE_DIR/shared_splits/keyence/all_img_split"
K_OUTPUT_DIR="$BASE_DIR/gen_swp/inference/micro_sam/keyence"

conda run -n "$CONDA_ENV" python "${PY_FILE}" \
  --input_dir "${CS_INPUT_DIR}" \
  --output_dir "${CS_OUTPUT_DIR}" \
  --split "${SPLIT}" \
  --mode $MODE \
  --scale_grid 0.50 \
  --tile_shape "512x512" \
  --halo "64x64" \
  --center_distance_threshold 0.3 \
  --boundary_distance_threshold 0.3 \
  --foreground_threshold 0.7 \
  --distance_smoothing 0.0 \
  --foreground_smoothing 0.5

conda run -n "$CONDA_ENV" python "${PY_FILE}" \
  --input_dir "${K_INPUT_DIR}" \
  --output_dir "${K_OUTPUT_DIR}" \
  --mode $MODE \
  --scale_grid 0.50 \
  --tile_shape "512x512" \
  --halo "32x32" \
  --center_distance_threshold 0.3 \
  --boundary_distance_threshold 0.3 \
  --foreground_threshold 0.3 \
  --distance_smoothing 0.0 \
  --foreground_smoothing 0.5
