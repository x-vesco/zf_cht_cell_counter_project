#!/bin/bash
#SBATCH --job-name=all_cbd
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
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
  SCALE_FACTOR=8 NO_CHT=1 IMG_TYPE=combined SPLIT_TYPE=patches \
  IMG_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/patches \
  GEOM_CONFIG=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/geom_config.json \
  MODEL='cellpose_sam' CELLPOSE_GENERALIST_BATCH_SIZE=4 CELLPOSE_EAGER_TEST_LOAD=1 \
  bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
) &

(
  SCALE_FACTOR=8 NO_CHT=1 IMG_TYPE=combined SPLIT_TYPE=patches \
  IMG_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/patches \
  GEOM_CONFIG=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/geom_config.json \
  MODEL='micro_sam' MICROSAM_GENERALIST_BATCH_SIZE=4 MICROSAM_EAGER_TEST_LOAD=1 \
  bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
) &

(
   PERCENTS=75 STARDIST_EAGER_TEST_LOAD=1 NO_CHT=1 IMG_TYPE=combined \
   SPLIT_TYPE=patches IMG_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/patches \
   GEOM_CONFIG=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/geom_config.json \
   TOTAL_MEMORY=24000 MODEL="stardist" \
   bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/stardist_only_generalist_sweep.sh
) &
wait
