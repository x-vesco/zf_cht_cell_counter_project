#!/bin/bash
#SBATCH --job-name=sd_75_100_chem
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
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

export PERCENTS="75 100"
export NO_CHT=1
export IMG_TYPE=chem_screen
export F_ONE_NONIMPROVE=2
export MAX_EPOCHS=5
export EPOCH_INTERVAL=2
export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/temporary_test_dir/TEST_DEL2_chem_screen_cht_loop/full_img_split'
# export IMG_DIR='/home/OSUMC.EDU/vesc06/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/all_img_split'

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

bash /workspace/xavier_workspace/cellpose_r_modeling/python/experiments/in_lab_shell/stardist_only_generalist_sweep.sh

