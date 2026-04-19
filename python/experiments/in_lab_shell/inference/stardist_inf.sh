#!/bin/bash
#SBATCH --job-name=sd_inf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=20G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail

export CONDA_ENV="sdst_env"
export NO_CHT=1
export IMG_TYPE=keyence
export INPUT_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/keyence/all_img_split
export OUTPUT_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/gen_swp/inference/stardist
export SPLIT="test"

PY_FILE=$HOME/xavier_workspace/cellpose_r_modeling/python/experiments/stardist/sweep_inference_stardist.py

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

conda run -n "$CONDA_ENV" python -c "import sys; print(sys.executable); print(sys.version)"
test -f "$PY_FILE" && echo "PY_FILE exists" || echo "PY_FILE missing: $PY_FILE"

conda run -n "$CONDA_ENV" python $PY_FILE \
  --input_dir $INPUT_DIR \
  --split $SPLIT \
  --output_dir $OUTPUT_DIR \
  --no_cht $NO_CHT \
  --pretrained_models 2D_versatile_fluo \
  --rgb_to_grey_values pick_red \
  --normalize_cutoffs 0.5:99 \
  --scale_grid 1.0 \
  --nms_thresh_grid 0.4 \
  --prob_thresh_grid 0.4 \
  --no_cht 1 \
  --crop_to_cht_bbox 0
