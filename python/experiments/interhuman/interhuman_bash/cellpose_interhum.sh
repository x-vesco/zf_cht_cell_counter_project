#!/usr/bin/env bash
set -euo pipefail

## FIRST, DECLARING ALL THE NEEDED VARIABLES
declare -i CFD=640
declare -i PH=128
INF_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/konur_count_comp/cellpose_sam"
COMP_DIR="$HOME/network/X/Labs/Blaser/staff/keyence imaging data/Baker Lab/4.17.25 72hr decit treatment runxmchrry red/Konur/Counted"
PATCH_DIR="$INF_DIR/patches"
ROI_DF="$INF_DIR/cellpose_sam_roi.csv"

## micro-sam specific variables
MODEL_PATH="/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_tail_image_annotations_chem_screen_temp_root_cpsam_090125_lr5e-05_ft1.0_ct-0.5_ep400"

## conda init
source "$(conda info --base)/etc/profile.d/conda.sh"

## copy & patch
conda activate zf_cht_cell_counter_test
cd "$HOME/xavier_workspace/cellpose_r_modeling/python/comparision_analysis"
python a01_interhuman_before_run.py \
  --original_dir "$COMP_DIR" \
  --inference_dir "$INF_DIR" \
  --patch_height "$PH" \
  --cht_final_dim "$CFD"
conda deactivate

## stardist inference
conda activate tail_label
python run_SAM.py --test_dir "$PATCH_DIR" \
--pretrained_model "$MODEL_PATH"

conda deactivate

## stitch + agreement/metrics
conda activate zf_cht_cell_counter_test
python a02_interhuman_after_run.py \
  --inf_dir "$INF_DIR" \
  --roi_dir "$COMP_DIR" \
  --roi_df_path "$ROI_DF" \
  --cht_final_dim "$CFD"
conda deactivate
