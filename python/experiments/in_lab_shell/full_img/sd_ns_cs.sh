#!/bin/bash
#SBATCH --job-name=sd_ns_cs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail

export MAX_EPOCHS=5
export EPOCH_INTERVAL=1
export F_ONE_NONIMPROVE="${F_ONE_NONIMPROVE:-50}"

export USE_GOAL_DIAMETER=0
export STARDIST_EAGER_TEST_LOAD=1
export FINAL_HW=
export SCALE_FACTOR=
export NO_CHT=1
export IMG_TYPE=chem_screen
export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/all_img_split'

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/stardist_only_generalist_sweep.sh
