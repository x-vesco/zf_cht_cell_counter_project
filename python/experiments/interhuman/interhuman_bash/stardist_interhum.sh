#!/usr/bin/env bash
set -euo pipefail

## FIRST, DECLARING ALL THE NEEDED VARIABLES
declare -i CFD=640
declare -i PH=128
INF_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/konur_count_comp/stardist"
COMP_DIR="$HOME/network/X/Labs/Blaser/staff/keyence imaging data/Baker Lab/4.17.25 72hr decit treatment runxmchrry red/Konur/Counted"
PATCH_DIR="$INF_DIR/patches"
ROI_DF="$INF_DIR/stardist_roi.csv"

## stardist specific variables
MODEL_DIR="/workspace/ai_imaging_models/models/stardist"
LN="stardist_vers_fluo_finetune"

## resolve script paths based on repository root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
INTERHUMAN_DIR="$REPO_ROOT/python/experiments/interhuman"
STARDIST_DIR="$REPO_ROOT/python/experiments/stardist"

## conda init
source "$(conda info --base)/etc/profile.d/conda.sh"

## copy & patch
conda activate zf_cht_cell_counter_test
cd "$HOME/xavier_workspace/zf_cht_cell_counter_project/python/comparision_analysis"
python a01_interhuman_before_run.py \
python "$INTERHUMAN_DIR/a01_interhuman_before_run.py" \
  --original_dir "$COMP_DIR" \
  --inference_dir "$INF_DIR" \
  --patch_height "$PH" \
  --cht_final_dim "$CFD"
conda deactivate

## stardist inference
conda activate sdst_env
python run_stardist.py \
python "$STARDIST_DIR/run_stardist.py" \
  --patch_dir "$PATCH_DIR" \
  --model_dir "$MODEL_DIR" \
  --local_name "$LN" \
  --scale_factor 2
conda deactivate

## stitch + agreement/metrics
conda activate zf_cht_cell_counter_test
python a02_interhuman_after_run.py \
python "$INTERHUMAN_DIR/a02_interhuman_after_run.py" \
  --inf_dir "$INF_DIR" \
  --roi_dir "$COMP_DIR" \
  --roi_df_path "$ROI_DF" \
  --cht_final_dim "$CFD"
conda deactivate
