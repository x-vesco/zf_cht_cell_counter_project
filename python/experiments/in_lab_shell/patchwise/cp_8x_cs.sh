#!/bin/bash
#SBATCH --job-name=sf8_cp_cs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail
mkdir -p logs

export SCALE_FACTOR=8
export NO_CHT=1
export IMG_TYPE=chem_screen
export SPLIT_TYPE=patches
export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/patches'
export GEOM_CONFIG='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/geom_config.json'
export MODEL="cellpose_sam"
export CELLPOSE_GENERALIST_BATCH_SIZE=4
export CELLPOSE_EAGER_TEST_LOAD=1

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

bash /workspace/xavier_workspace/zf_cht_cell_counter_project/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
