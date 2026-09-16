#!/bin/bash
#SBATCH --job-name=unet_bs_probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Probe run_count U-Net CHT and HSPC segmentation batch sizes without
# repeatedly running cht_patching.py. By default this runs batch sizes 1 and 2
# for chem_screen and keyence. The combined dataset is patch-only and supports
# HSPC predictions only from BASE_DIR/combined/patches/validation.
#
# Path variables (defaults target shared_splits validation folders; override if needed):
#   BASE_DIR=$HOME/network/.../shared_splits
#   CHEM_SCREEN_IMG_DIR=$BASE_DIR/chem_screen/all_img_split/validation
#   KEYENCE_IMG_DIR=$BASE_DIR/keyence/all_img_split/validation
#   COMBINED_IMG_DIR=$BASE_DIR/combined/all_img_split/validation
#   COMBINED_CROP_ROTATED_DIR=$BASE_DIR/combined/crop_and_rotated/validation
#   COMBINED_PATCH_DIR=$BASE_DIR/combined/patches/validation
#   BASE_INF_DIR=$HOME/network/.../unet_batch_size_probe
#   DATASETS=chem_screen,keyence,combined
#   STAGES=cht,hspc
#   BATCH_SIZES=1,2
#   RUN_CSV=/path/to/runs.csv  # optional columns: DATASETS,STAGES,BATCH_SIZES,CHT_BATCH_SIZES,HSPC_BATCH_SIZES
#   HSPC_IMG_TYPE=             # optional override; defaults to each dataset's model family
#   PREP_PATCHES=0             # set to 1 to do one preprocessing/full run if patches are missing
#   GROUP_HSPC_PATCHES_BY_ROOT=0 # set to 1 to add --group_hspc_patches_by_root to HSPC probes
#   CONDA_ENV=zf_cht_cell_counter_test

set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
CONDA_ENV="${CONDA_ENV:-zf_cht_cell_counter_test}"
BASE_DIR="${BASE_DIR:-$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits}"
BASE_INF_DIR="${BASE_INF_DIR:-$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/unet_batch_size/b_12_probe}"
CHEM_SCREEN_IMG_DIR="${CHEM_SCREEN_IMG_DIR:-$BASE_DIR/chem_screen/all_img_split/validation}"
KEYENCE_IMG_DIR="${KEYENCE_IMG_DIR:-$BASE_DIR/keyence/all_img_split/validation}"
COMBINED_IMG_DIR="${COMBINED_IMG_DIR:-$BASE_DIR/combined/all_img_split/validation}"
COMBINED_CROP_ROTATED_DIR="${COMBINED_CROP_ROTATED_DIR:-$BASE_DIR/combined/crop_and_rotated/validation}"
COMBINED_PATCH_DIR="${COMBINED_PATCH_DIR:-$BASE_DIR/combined/patches/validation}"
DATASETS="${DATASETS:-chem_screen,keyence}"
STAGES="${STAGES:-cht,hspc}"
BATCH_SIZES="${BATCH_SIZES:-1,2}"
RUN_CSV="${RUN_CSV:-}"
HSPC_IMG_TYPE="${HSPC_IMG_TYPE:-}"
PREP_PATCHES="${PREP_PATCHES:-0}"
GROUP_HSPC_PATCHES_BY_ROOT="${GROUP_HSPC_PATCHES_BY_ROOT:-0}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$LOG_DIR" "$BASE_INF_DIR"

command -v conda >/dev/null 2>&1 || { echo "Missing conda on PATH" >&2; exit 1; }
export PYTHONPATH="$(dirname "$REPO_DIR")/zf_cht_cell_counter/src${PYTHONPATH:+:$PYTHONPATH}"
unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

_trim() {
  local x="$1"
  x="${x#"${x%%[![:space:]]*}"}"
  x="${x%"${x##*[![:space:]]}"}"
  printf '%s' "$x"
}

_resolved_split_dir() {
  local base_dir="$1"
  local split_name="$2"
  if [[ -n "$split_name" && -d "$base_dir/$split_name" ]]; then
    printf '%s' "$base_dir/$split_name"
  else
    printf '%s' "$base_dir"
  fi
}

_combined_patch_dir() {
  printf '%s' "$COMBINED_PATCH_DIR"
}

_combined_crop_rotated_dir() {
  printf '%s' "$COMBINED_CROP_ROTATED_DIR"
}

_img_dir_for_dataset() {
  case "$1" in
    # chem_screen uses run_count's split CHT configuration: images under/equal
    # to the configured cutoff use the small-image model, and larger images use
    # the large-image model. Both groups come from this validation directory.
    chem_screen) printf '%s' "$CHEM_SCREEN_IMG_DIR" ;;
    keyence) printf '%s' "$KEYENCE_IMG_DIR" ;;
    combined) printf '%s' "$COMBINED_IMG_DIR" ;;
    *) echo "Unknown dataset: $1" >&2; return 1 ;;
  esac
}

_patch_dir_for_dataset() {
  case "$1" in
    combined) _combined_patch_dir ;;
    *) printf '%s' "" ;;
  esac
}

_has_patches() {
  local inf_dir="$1"
  local patches_dir="$inf_dir/patches"
  [[ -d "$patches_dir" || -L "$patches_dir" ]] || return 1
  if find -L "$patches_dir" -type f \( -name '*.png' -o -name '*.npy' -o -name '*.tif' -o -name '*.tiff' -o -name '*.jpg' -o -name '*.jpeg' -o -name '*.nd2' \) -print -quit | grep -q .; then
    return 0
  fi
  # Some patch-only datasets contain sidecars or an extension not known to this
  # shell helper. Treat any regular file under patches as enough to let run_count
  # perform the authoritative model-input filtering and error reporting.
  find -L "$patches_dir" -type f -print -quit | grep -q .
}

_link_dir_entries() {
  local src_dir="$1"
  local dst_dir="$2"
  local label="$3"
  if [[ ! -d "$src_dir" ]]; then
    echo "[ERROR] Combined $label directory does not exist: $src_dir" >&2
    exit 1
  fi
  mkdir -p "$dst_dir"
  local src_path dst_path
  shopt -s nullglob dotglob
  for src_path in "$src_dir"/*; do
    dst_path="$dst_dir/$(basename "$src_path")"
    if [[ -L "$dst_path" ]]; then
      local existing_target
      existing_target="$(readlink "$dst_path")"
      if [[ "$existing_target" == "$src_path" && -e "$dst_path" ]]; then
        continue
      fi
      echo "[INFO] Replacing stale combined $label symlink: $dst_path -> $existing_target"
      rm "$dst_path"
    elif [[ -e "$dst_path" ]]; then
      continue
    fi
    ln -s "$src_path" "$dst_path"
  done
  shopt -u nullglob dotglob
  echo "[INFO] Linked combined $label entries: $dst_dir -> $src_dir"
}

_copy_dir_entries() {
  local src_dir="$1"
  local dst_dir="$2"
  local label="$3"
  if [[ ! -d "$src_dir" ]]; then
    echo "[ERROR] Combined $label directory does not exist: $src_dir" >&2
    exit 1
  fi
  mkdir -p "$dst_dir"
  local src_path dst_path
  shopt -s nullglob dotglob
  for src_path in "$src_dir"/*; do
    dst_path="$dst_dir/$(basename "$src_path")"
    if [[ -L "$dst_path" ]]; then
      echo "[INFO] Removing stale combined $label symlink before copying: $dst_path -> $(readlink "$dst_path")"
      rm "$dst_path"
    elif [[ -e "$dst_path" ]]; then
      continue
    fi
    cp -a "$src_path" "$dst_path"
  done
  shopt -u nullglob dotglob
  echo "[INFO] Copied combined $label entries: $dst_dir <- $src_dir"
}

_attach_combined_layout() {
  local inf_dir="$1"
  local patch_dir
  local crop_rotated_dir
  patch_dir="$(_combined_patch_dir)"
  crop_rotated_dir="$(_combined_crop_rotated_dir)"
  mkdir -p "$inf_dir"
  _link_dir_entries "$COMBINED_IMG_DIR" "$inf_dir" "all_img_split"
  _copy_dir_entries "$patch_dir" "$inf_dir/patches" "patches"
  _copy_dir_entries "$crop_rotated_dir" "$inf_dir/crop_and_rotated" "crop_and_rotated"
}

_attach_patch_dir() {
  local patch_dir="$1"
  local inf_dir="$2"
  [[ -n "$patch_dir" ]] || return 0
  if [[ ! -d "$patch_dir" ]]; then
    echo "[ERROR] Patch directory does not exist: $patch_dir" >&2
    exit 1
  fi
  mkdir -p "$inf_dir"
  local attached_path="$inf_dir/patches"
  if [[ -L "$attached_path" ]]; then
    local existing_target
    existing_target="$(readlink "$attached_path")"
    if [[ "$existing_target" == "$patch_dir" ]]; then
      return 0
    fi
    if ! _has_patches "$inf_dir"; then
      rm "$attached_path"
    else
      echo "[INFO] Reusing existing patches symlink at $attached_path -> $existing_target"
      return 0
    fi
  elif [[ -d "$attached_path" ]]; then
    if _has_patches "$inf_dir"; then
      echo "[INFO] Reusing existing patches directory at $attached_path"
      return 0
    fi
    if rmdir "$attached_path" 2>/dev/null; then
      :
    else
      echo "[ERROR] Existing patches directory has no detectable patch files and is not empty: $attached_path" >&2
      exit 1
    fi
  elif [[ -e "$attached_path" ]]; then
    echo "[ERROR] Cannot attach patch directory because $attached_path exists and is not a directory/symlink" >&2
    exit 1
  fi
  ln -s "$patch_dir" "$attached_path"
  echo "[INFO] Attached patch directory: $attached_path -> $patch_dir"
}

_run_probe() {
  local dataset="$(_trim "$1")"
  local stage="$(_trim "$2")"
  local batch_size="$(_trim "$3")"

  [[ -n "$dataset" && -n "$stage" && -n "$batch_size" ]] || { echo "[ERROR] dataset, stage, and batch_size are required" >&2; exit 1; }
  if [[ "$dataset" == "combined" && "$stage" != "hspc" ]]; then
    echo "[WARN] Skipping dataset=combined stage=$stage: combined is patch-only and cannot run CHT prediction."
    return 0
  fi

  local img_dir="$(_img_dir_for_dataset "$dataset")"
  local patch_dir="$(_patch_dir_for_dataset "$dataset")"
  local inf_dir="$BASE_INF_DIR/$dataset"
  local hspc_img_type="${HSPC_IMG_TYPE:-$dataset}"

  if [[ -z "$img_dir" || ! -e "$img_dir" ]]; then
    echo "[ERROR] Set ${dataset^^}_IMG_DIR/COMBINED_IMG_DIR to a valid path for dataset=$dataset" >&2
    exit 1
  fi

  mkdir -p "$inf_dir"
  if [[ "$dataset" == "combined" ]]; then
    _attach_combined_layout "$inf_dir"
  else
    _attach_patch_dir "$patch_dir" "$inf_dir"
  fi

  if [[ "$PREP_PATCHES" == "1" && "$stage" == "hspc" ]] && ! _has_patches "$inf_dir"; then
    echo "[INFO] Preparing reusable CHT-derived patches once for $dataset in $inf_dir"
    conda run --no-capture-output -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.run_count \
      --img_dir "$img_dir" \
      --inf_dir "$inf_dir" \
      --img_type "$dataset" \
      --hspc_img_type "$hspc_img_type" \
      --mode full \
      --batch_size 1 \
      --benchmark_compute \
      --benchmark_name "${dataset}_prep_b1" \
      --keep_existing_cht_masks
  fi

  if [[ "$stage" == "hspc" ]] && ! _has_patches "$inf_dir"; then
    if [[ "$dataset" == "combined" ]]; then
      echo "[WARN] No patch files detected under $inf_dir/patches after linking combined layout; proceeding so run_count can perform final input discovery."
    else
      echo "[WARN] Skipping HSPC probe for $dataset: no existing patches under $inf_dir. Set PREP_PATCHES=1 for CHT-derived datasets."
      return 0
    fi
  fi

  echo "[INFO] dataset=$dataset stage=$stage batch_size=$batch_size hspc_img_type=$hspc_img_type group_hspc_patches_by_root=$GROUP_HSPC_PATCHES_BY_ROOT"
  local mode="tail"
  local extra_stage_args=(--benchmark_stages cht)
  if [[ "$stage" == "hspc" ]]; then
    mode="full"
    extra_stage_args=(--benchmark_stages hspc --skip_cht_patching --keep_existing_cht_masks)
    case "${GROUP_HSPC_PATCHES_BY_ROOT,,}" in
      1|true|yes|y|on)
        extra_stage_args+=(--group_hspc_patches_by_root)
        ;;
    esac
  fi

  conda run --no-capture-output -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.run_count \
    --img_dir "$img_dir" \
    --inf_dir "$inf_dir" \
    --img_type "$dataset" \
    --hspc_img_type "$hspc_img_type" \
    --mode "$mode" \
    --batch_size "$batch_size" \
    --benchmark_compute \
    --benchmark_name "${dataset}_${stage}_b${batch_size}" \
    "${extra_stage_args[@]}"
}

if [[ -n "$RUN_CSV" ]]; then
  python - "$RUN_CSV" "$DATASETS" "$STAGES" "$BATCH_SIZES" <<'PY' | while IFS=$'\t' read -r dataset stage batch_size; do
import csv
import sys

csv_path, default_datasets, default_stages, default_batches = sys.argv[1:5]

def get(row, *names, default=""):
    lower = {str(k).strip().lower(): v for k, v in row.items() if k is not None}
    for name in names:
        value = lower.get(name.lower())
        if value not in (None, ""):
            return str(value)
    return default

def split_values(value):
    return [x.strip() for x in str(value).replace(";", ",").split(",") if x.strip()]

def stage_batches(row, stage):
    stage_key = stage.strip().lower()
    if stage_key == "cht":
        value = get(row, "CHT_BATCH_SIZES", "cht_batch_sizes", "cht_batch_size", default="")
    elif stage_key == "hspc":
        value = get(row, "HSPC_BATCH_SIZES", "hspc_batch_sizes", "hspc_batch_size", default="")
    else:
        value = ""
    if not value:
        value = get(row, "BATCH_SIZES", "batch_size", "batch_sizes", default=default_batches)
    return split_values(value)

with open(csv_path, newline="") as fh:
    reader = csv.DictReader(fh)
    for row in reader:
        datasets = split_values(get(row, "DATASETS", "dataset", "datasets", default=default_datasets))
        stages = split_values(get(row, "STAGES", "stage", "stages", default=default_stages))
        for dataset in datasets:
            for stage in stages:
                for batch_size in stage_batches(row, stage):
                    print("\t".join((dataset, stage, batch_size)))
PY
    _run_probe "$dataset" "$stage" "$batch_size"
  done
else
  IFS=',' read -r -a dataset_list <<< "$DATASETS"
  IFS=',' read -r -a stage_list <<< "$STAGES"
  IFS=',' read -r -a batch_list <<< "$BATCH_SIZES"
  for dataset in "${dataset_list[@]}"; do
    for stage in "${stage_list[@]}"; do
      for batch_size in "${batch_list[@]}"; do
        _run_probe "$dataset" "$stage" "$batch_size"
      done
    done
  done
fi
