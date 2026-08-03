#!/bin/bash
#SBATCH --job-name=all_cp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=180G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

(
  CROP_TO_CHT_BBOX=1 PERCENTS=33.33 NO_CHT=1 IMG_TYPE=chem_screen SPLIT_TYPE=cht \
  IMG_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/all_img_split \
  MODEL='cellpose_sam' CELLPOSE_GENERALIST_BATCH_SIZE=2 CELLPOSE_EAGER_TEST_LOAD=1 \
  bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
) &

(
  CROP_TO_CHT_BBOX=1 PERCENTS=33.33 NO_CHT=1 IMG_TYPE=combined SPLIT_TYPE=cht \
  IMG_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/all_img_split \
  MODEL='cellpose_sam' CELLPOSE_GENERALIST_BATCH_SIZE=2 CELLPOSE_EAGER_TEST_LOAD=1 \
  bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
) &

(
  CROP_TO_CHT_BBOX=1 PERCENTS=50 NO_CHT=1 IMG_TYPE=keyence SPLIT_TYPE=cht \
  IMG_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/keyence/all_img_split \
  MODEL='cellpose_sam' CELLPOSE_GENERALIST_BATCH_SIZE=2 CELLPOSE_EAGER_TEST_LOAD=1 \
  bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
) &
wait
