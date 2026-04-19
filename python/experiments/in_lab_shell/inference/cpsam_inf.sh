#!/bin/bash
#SBATCH --job-name=cp_inf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=10G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail

export CONDA_ENV="tail_label"
export NO_CHT=1
export IMG_TYPE=keyence
export INPUT_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/keyence/all_img_split
export OUTPUT_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/gen_swp/inference/cellpose_sam
export SPLIT="test"

PY_FILE=$HOME/xavier_workspace/cellpose_r_modeling/python/experiments/cellpose_sam/sweep_cpsam_inference.py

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
  --flow_threshold_grid "0.4" \
  --cellprob_threshold_grid "-0.5" \
  --scale_grid 1.0 \
  --niter_grid "0" \
  --crop_to_cht_bbox
