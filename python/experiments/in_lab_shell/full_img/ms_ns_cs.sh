#!/bin/bash
#SBATCH --job-name=ns_ms_cs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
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
mkdir -p logs

export USE_GOAL_DIAMETER=0
export MICROSAM_EAGER_TEST_LOAD=1
export FINAL_HW=""
export SCALE_FACTOR=""
export NO_CHT=1
export IMG_TYPE=chem_screen
export MODEL="micro_sam"
export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/all_img_split'

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

bash "/workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh"
