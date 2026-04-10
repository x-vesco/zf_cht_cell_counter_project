#!/bin/bash
#SBATCH --job-name=sf8_ms_cs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail
mkdir -p logs

export SCALE_FACTOR=8
export NO_CHT=1
export IMG_TYPE=combined
export SPLIT_TYPE=patches
export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/patches'
export GEOM_CONFIG='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/geom_config.json'
export MODEL="cellpose_sam"
export CELLPOSE_GENERALIST_BATCH_SIZE=4
export CELLPOSE_EAGER_TEST_LOAD=1

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

bash /workspace/xavier_workspace/cellpose_r_modeling/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
