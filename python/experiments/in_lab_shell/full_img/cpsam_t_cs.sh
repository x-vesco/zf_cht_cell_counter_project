#!/bin/bash
#SBATCH --job-name=cpsam_third_key
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=220G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

mkdir -p logs
set -euo pipefail

export SPLIT_TYPE=full_img
export CELLPOSE_EAGER_TEST_LOAD=1
export CELLPOSE_MAX_TEST_SAMPLES=10
export PERCENTS="33.33"
export NO_CHT=1
export IMG_TYPE=chem_screen
export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/all_img_split'
export MODEL="cellpose_sam"

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
