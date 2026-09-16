#!/usr/bin/env bash
#SBATCH --job-name=val_ppl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

export ZF_DISABLE_NVML=1
# unset LD_LIBRARY_PATH  # only keep this if needed to avoid CUDA/NVML conflicts

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"

BASE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/uw_images_alt/all_img_split/validation"
CONDA_ENV="zf_cht_cell_counter_test"

SAVE_ROOT="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/uw_images/full_sweep_alt/val_inference_upd_cht_R"

export PYTHONPATH="$SRC:${PYTHONPATH:-}"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

mkdir -p logs "$SAVE_ROOT"

cd "$SRC"

run_combo_json () {
  local hspc_starting_model="$1"
  local cht_starting_model="$2"

  local save_key="${hspc_starting_model}_${cht_starting_model}_0"
  local tr_save_dir="${SAVE_ROOT}/${save_key}"

  mkdir -p "$tr_save_dir"

  echo "Running combo:"
  echo "  HSPC starting model: ${hspc_starting_model}"
  echo "  CHT starting model:  ${cht_starting_model}"
  echo "  SAVE:                ${tr_save_dir}"

  conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.run_count \
    --img_dir "$BASE_DIR" \
    --inf_dir "$tr_save_dir" \
    --hspc_img_type "$hspc_starting_model" \
    --cht_img_type "$cht_starting_model" \
    --batch_size 16 \
    --save_inst_npy \
    --compare_inst_seg \
    --save_inst_overlap \
    --cht_nd2_chan "R" \
    --hspc_nd2_chan "G" \
    --nd2_rgb_index "GR" \
    --patch_output_mode "npy" \
    --write_crop_and_rotated \
    --compare_inst_full_gt_seg_dir "$BASE_DIR" \
    --auto_rescale_cell_area 150
}

echo "inf_dir root: $SAVE_ROOT"

hspc_starting_models=("keyence" "combined")
cht_starting_model="keyence"

unset LD_LIBRARY_PATH

for hspc_starting_model in "${hspc_starting_models[@]}"; do
  run_combo_json "$hspc_starting_model" "$cht_starting_model"
done

echo "by_combo_inference run complete."
