#!/usr/bin/env bash
#SBATCH --job-name=val_ppl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:blackwell:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

export ZF_DISABLE_NVML=1
LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
BASE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/combined_dirs/chem_screen_upd"
CONDA_ENV="zf_cht_cell_counter_test"
SAVE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/gen_swp/inference/own_methods/full_pipeline/treat_untreat_upd_full_count"
swp_path="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/chem_screen/treatment_untreat_comb_sweep"
gpu0_swp="${swp_path}/gpu0"
gpu1_swp="${swp_path}/gpu1"
gpu0_tr=("ibrutinib" "quizartinib")
gpu1_tr=("crenolanib" "dactinomycin" "gilteritinib")

unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

cd "$SRC"

for treatment in "${gpu0_tr[@]}"; do
  echo "GPU0 treatment: ${treatment}"
  echo "Path: ${gpu0_swp}"
  json_path="${gpu0_swp}/${treatment}.json"
  config_path="${gpu0_swp}/${treatment}_config.csv"
  tr_save_dir=${SAVE_DIR}/${treatment}
  conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.run_count \
      --img_dir "$BASE_DIR" \
      --img_type "self_trained" \
      --inf_dir $tr_save_dir \
      --batch_size 4 \
      --save_inst_npy \
      --compare_inst_seg \
      --save_inst_overlap \
      --alt_json $json_path \
      --specify_images "config" \
      --file_config_path $config_path \
      --write_crop_and_rotated \
      --compare_inst_full_gt_seg_dir "$BASE_DIR"

done

for treatment in "${gpu1_tr[@]}"; do
  echo "GPU1 treatment: ${treatment}"
  echo "Path: ${gpu1_swp}"
  json_path="${gpu1_swp}/${treatment}.json"
  config_path="${gpu1_swp}/${treatment}_config.csv"
  tr_save_dir=${SAVE_DIR}/${treatment}
  conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.run_count \
      --img_dir "$BASE_DIR" \
      --img_type "self_trained" \
      --inf_dir $tr_save_dir \
      --batch_size 4 \
      --save_inst_npy \
      --compare_inst_seg \
      --save_inst_overlap \
      --alt_json $json_path \
      --specify_images "config" \
      --file_config_path $config_path \
      --write_crop_and_rotated \
      --compare_inst_full_gt_seg_dir "$BASE_DIR"
done

