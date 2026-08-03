#!/bin/bash
#SBATCH --job-name=ms_inf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=vesco.16@osu.edu

set -euo pipefail

export CONDA_ENV="zf_cht_cell_counter_test"

CS_FILE="$HOME/xavier_workspace/zf_cht_cell_counter_project/python/experiments/analysis/inst_seg_cs.py"
K_FILE="$HOME/xavier_workspace/zf_cht_cell_counter_project/python/experiments/analysis/inst_seg_k.py"

mkdir -p logs

echo "Starting chem_screen and keyence sweeps at the same time..."

conda run -n "$CONDA_ENV" python "$CS_FILE" > logs/chem_screen_${SLURM_JOB_ID}.out 2> logs/chem_screen_${SLURM_JOB_ID}.err &
CS_PID=$!

conda run -n "$CONDA_ENV" python "$K_FILE" > logs/keyence_${SLURM_JOB_ID}.out 2> logs/keyence_${SLURM_JOB_ID}.err &
K_PID=$!

wait $CS_PID
wait $K_PID

echo "done!"
