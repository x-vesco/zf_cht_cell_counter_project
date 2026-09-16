#!/usr/bin/env bash
#SBATCH --job-name=own_lat_cv2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
BASE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits"
SAVE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/gen_swp/inference/own_methods/upd_pipeline_throughput_cv2_roi_local"

CONDA_ENV="${CONDA_ENV:-zf_cht_cell_counter_test}"
SPLITS="${SPLITS:-combined keyence chem_screen}"
SOURCE_IMAGE_BATCH_SIZE="${SOURCE_IMAGE_BATCH_SIZE:-1}"
PATCH_BATCH_SIZE="${PATCH_BATCH_SIZE:-${BATCH_SIZE:-16}}"
PREPROCESSING_BACKEND="${PREPROCESSING_BACKEND:-cv2_roi_local}"

# Optional CSV with columns:
# SPLIT,CHT_BATCH_SIZE,HSPC_BATCH_SIZE
BATCH_CSV="${BATCH_CSV:-}"

unset LD_LIBRARY_PATH
export PYTHONPATH="$SRC:${PYTHONPATH:-}"

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
    exit 1
fi

mkdir -p "$SAVE_DIR"
echo "Outputs will be written under: $SAVE_DIR"
cd "$SRC"

run_latency() {
    local split="$1"
    local cht_batch_size="$2"
    local hspc_batch_size="$3"

    echo "Processing latency benchmark for $split"
    echo "cht_batch_size=$cht_batch_size; hspc_batch_size=$hspc_batch_size; preprocessing_backend=$PREPROCESSING_BACKEND"

    local split_dir="$BASE_DIR/$split/all_img_split/validation"
    local run_name="cht_b${cht_batch_size}_hspc_b${hspc_batch_size}_${PREPROCESSING_BACKEND}"
    local split_save_dir="$SAVE_DIR/$split/$run_name"
    local benchmark_name="${split}_full_pipeline_latency_${run_name}"

    if [[ ! -d "$split_dir" ]]; then
        echo "ERROR: Split directory not found: $split_dir" >&2
        return 1
    fi

    mkdir -p "$split_save_dir"

    conda run --no-capture-output -n "$CONDA_ENV" \
        python -m zf_cht_cell_counter.cli.run_count \
        --img_dir "$split_dir" \
        --img_type "$split" \
        --inf_dir "$split_save_dir" \
        --mode full \
        --batch_size "$cht_batch_size" \
        --source_image_batch_size "$cht_batch_size" \
        --patch_batch_size "$hspc_batch_size" \
        --cht_preprocessing_backend "$PREPROCESSING_BACKEND" \
        --benchmark_compute \
        --benchmark_name "$benchmark_name" \
        --save_inst_npy
}

if [[ -n "$BATCH_CSV" ]]; then
    if [[ ! -f "$BATCH_CSV" ]]; then
        echo "ERROR: Batch CSV not found: $BATCH_CSV" >&2
        exit 1
    fi

    header="$(head -n 1 "$BATCH_CSV" | tr -d '\r')"
    expected_header="SPLIT,CHT_BATCH_SIZE,HSPC_BATCH_SIZE"

    if [[ "$header" != "$expected_header" ]]; then
        echo "ERROR: CSV header must be: $expected_header" >&2
        echo "Found: $header" >&2
        exit 1
    fi

    echo "Using batch configurations from: $BATCH_CSV"

    while IFS=',' read -r split cht_batch_size hspc_batch_size ||
          [[ -n "${split}${cht_batch_size}${hspc_batch_size}" ]]; do

        split="${split//$'\r'/}"
        cht_batch_size="${cht_batch_size//$'\r'/}"
        hspc_batch_size="${hspc_batch_size//$'\r'/}"

        # Skip blank rows.
        [[ -z "$split" && -z "$cht_batch_size" && -z "$hspc_batch_size" ]] && continue

        if [[ -z "$split" ||
              ! "$cht_batch_size" =~ ^[1-9][0-9]*$ ||
              ! "$hspc_batch_size" =~ ^[1-9][0-9]*$ ]]; then
            echo "ERROR: Invalid CSV row: $split,$cht_batch_size,$hspc_batch_size" >&2
            exit 1
        fi

        run_latency "$split" "$cht_batch_size" "$hspc_batch_size"
    done < <(tail -n +2 "$BATCH_CSV")

else
    echo "No BATCH_CSV provided; using the original latency-run configuration."

    for split in $SPLITS; do
        run_latency \
            "$split" \
            "$SOURCE_IMAGE_BATCH_SIZE" \
            "$PATCH_BATCH_SIZE"
    done
fi

echo "Full own-model cv2_roi_local latency sweep complete. Output root: $SAVE_DIR"
