#!/bin/bash
#SBATCH --job-name=sing_sd_inf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail

export CONDA_ENV="sdst_env"
export NO_CHT=1
BASE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images"
export SPLIT="validation"

PY_FILE="$HOME/xavier_workspace/zf_cht_cell_counter_project/python/experiments/stardist/sweep_inference_stardist.py"
LOG_DIR="$PWD/logs"
mkdir -p "$LOG_DIR"

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

conda run -n "$CONDA_ENV" python -c "import sys; print(sys.executable); print(sys.version)"
test -f "$PY_FILE" && echo "PY_FILE exists" || { echo "PY_FILE missing: $PY_FILE"; exit 1; }

CS_INPUT_DIR="$BASE_DIR/shared_splits/chem_screen/crop_by_cht"
CS_OUTPUT_DIR="$BASE_DIR/gen_swp/inference/stardist/chem_screen"
K_INPUT_DIR="$BASE_DIR/shared_splits/keyence/all_img_split"
K_OUTPUT_DIR="$BASE_DIR/gen_swp/inference/stardist/keyence"

conda run -n "$CONDA_ENV" python "${PY_FILE}" \
  --input_dir "$CS_INPUT_DIR" \
  --split "$SPLIT" \
  --output_dir "$CS_OUTPUT_DIR" \
  --pred_save_dir "$CS_OUTPUT_DIR/validation" \
  --no_cht 1 \
  --pretrained_models 2D_versatile_fluo \
  --rgb_to_grey_values pick_red \
  --normalize_cutoffs 1:99.8 \
  --scale_grid 0.25 \
  --nms_thresh_grid 0.3 \
  --prob_thresh_grid 0.4 \
  --crop_to_cht_bbox 0

conda run -n "$CONDA_ENV" python "${PY_FILE}" \
  --input_dir "$K_INPUT_DIR" \
  --split "$SPLIT" \
  --output_dir "$K_OUTPUT_DIR" \
  --pred_save_dir "$K_OUTPUT_DIR/validation" \
  --no_cht 1 \
  --pretrained_models 2D_versatile_fluo \
  --rgb_to_grey_values pick_red \
  --normalize_cutoffs 1:99.8 \
  --scale_grid 0.50 \
  --nms_thresh_grid 0.4 \
  --prob_thresh_grid 0.5 \
  --crop_to_cht_bbox 0
