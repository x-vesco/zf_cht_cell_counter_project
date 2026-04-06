#!/bin/bash
#SBATCH --job-name=up_batch_pw_ms_50_key
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail
mkdir -p logs

export PERCENTS="50"
export NO_CHT=1
export IMG_TYPE=keyence
export SPLIT_TYPE=patches
export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/keyence/patches'
export MODEL="micro_sam"
export MICROSAM_GENERALIST_BATCH_SIZE=8
export MICROSAM_EAGER_TEST_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

bash /workspace/xavier_workspace/cellpose_r_modeling/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
