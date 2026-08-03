#!/bin/bash
#SBATCH --job-name=sd_cs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=220G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail

export PERCENTS=75
export STARDIST_EAGER_TEST_LOAD=1
export NO_CHT=1
export IMG_TYPE=chem_screen
export SPLIT_TYPE=patches
export IMG_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/patches
export GEOM_CONFIG=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/geom_config.json
export MODEL="stardist"

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/stardist_only_generalist_sweep.sh

