#!/bin/bash
#SBATCH --job-name=TEST_ms_50_key
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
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
# export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/keyence/all_img_split'
export MODEL="micro_sam"

export F_ONE_NONIMPROVE=2
export MAX_EPOCHS=5
export EPOCH_INTERVAL=1
export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/keyence_fulltrain/full_img_split'

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

bash /workspace/xavier_workspace/cellpose_r_modeling/python/experiments/in_lab_shell/ms_cpsam_gen_sweep.sh
