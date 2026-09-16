#!/usr/bin/env bash
#SBATCH --job-name=val_ppl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

export ZF_DISABLE_NVML=1
LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
BASE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/uw_images_alt/all_img_split/validation"
CONDA_ENV="zf_cht_cell_counter_test"

ALT_JSON_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/uw_images/full_sweep_upd/alt_jsons/hspc_3em04_cht_3em04"
SAVE_ROOT="$(dirname "$(dirname "$ALT_JSON_DIR")")/val_inference/$(basename "$ALT_JSON_DIR")"
unset LD_LIBRARY_PATH

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

if [ ! -d "$ALT_JSON_DIR" ]; then
  echo "ERROR: ALT_JSON_DIR does not exist: $ALT_JSON_DIR" >&2
  exit 1
fi

cd "$SRC"

run_combo_json () {
  local json_path="$1"

  key="$(basename "$json_path" .json)"
  tr_save_dir="${SAVE_ROOT}/${key}"

  mkdir -p "$tr_save_dir"

  echo "Running combo key: ${key}"
  echo "JSON: ${json_path}"
  echo "SAVE: ${tr_save_dir}"

  conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.run_count \
    --img_dir "$BASE_DIR" \
    --img_type "self_trained" \
    --inf_dir "$tr_save_dir" \
    --batch_size 16 \
    --save_inst_npy \
    --compare_inst_seg \
    --save_inst_overlap \
    --alt_json "$json_path" \
    --cht_nd2_chan "R" \
    --hspc_nd2_chan "G" \
    --nd2_rgb_index "GR" \
    --patch_output_mode "npy" \
    --write_crop_and_rotated \
    --compare_inst_full_gt_seg_dir $BASE_DIR \
    --crop_rot_bbox_svg_dir "${tr_save_dir}/crop_rot_bbox" \
    --cht_bbox_svg_dir "${tr_save_dir}/cht_bbox_svg_dir" \
    --patch_bbox_svg_dir "${tr_save_dir}/patch_bbox"
}

mapfile -t json_files < <(find "$ALT_JSON_DIR" -maxdepth 1 -type f -name '*.json' | sort)

if [ "${#json_files[@]}" -eq 0 ]; then
  echo "ERROR: no .json files found in ALT_JSON_DIR: $ALT_JSON_DIR" >&2
  exit 1
fi

echo "Found ${#json_files[@]} combo json files in: $ALT_JSON_DIR"
echo "inf_dir root (parent of ALT_JSON_DIR): $SAVE_ROOT"

for json_path in "${json_files[@]}"; do
  run_combo_json "$json_path"
done

echo "by_combo_inference run complete."
