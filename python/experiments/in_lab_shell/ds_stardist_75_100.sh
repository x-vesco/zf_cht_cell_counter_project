#!/bin/bash
#SBATCH --job-name=sd_75_100_chem
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

export PERCENTS="75 100"
export NO_CHT=1
export IMG_TYPE=chem_screen
export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/all_img_split'

unset LD_LIBRARY_PATH

bash /workspace/xavier_workspace/cellpose_r_modeling/python/experiments/in_lab_shell/stardist_only_generalist_sweep.sh

