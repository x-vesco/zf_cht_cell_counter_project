#!/usr/bin/env bash
#SBATCH --job-name=own_lat_full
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
SAVE_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/gen_swp/inference/own_methods/upd_pipeline_latency"
CONDA_ENV="${CONDA_ENV:-zf_cht_cell_counter_test}"
SPLITS="${SPLITS:-keyence chem_screen combined}"

# Single-source-image latency: never batch multiple source images together.
SOURCE_IMAGE_BATCH_SIZE="${SOURCE_IMAGE_BATCH_SIZE:-1}"
# Patchwise HSPC inference may batch patches extracted from that one source image.
PATCH_BATCH_SIZE="${PATCH_BATCH_SIZE:-${BATCH_SIZE:-16}}"
unset LD_LIBRARY_PATH
export PYTHONPATH="$SRC:${PYTHONPATH:-}"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

mkdir -p "$SAVE_DIR"
echo "Running splits: $SPLITS"
echo "source_image_batch_size=$SOURCE_IMAGE_BATCH_SIZE; patch_batch_size=$PATCH_BATCH_SIZE"
echo "Outputs will be written under: $SAVE_DIR"
cd "$SRC"

for split in $SPLITS; do
    echo "Processing single-source-image latency benchmark for $split"
    SPLIT_DIR="$BASE_DIR/$split/all_img_split/validation"
    SPLIT_SAVE_DIR="$SAVE_DIR/$split/source_b${SOURCE_IMAGE_BATCH_SIZE}_patch_b${PATCH_BATCH_SIZE}"
    SINGLE_INPUT_ROOT="$SPLIT_SAVE_DIR/single_image_inputs"
    MANIFEST="$SPLIT_SAVE_DIR/single_source_latency_manifest.tsv"

    mkdir -p "$SPLIT_SAVE_DIR" "$SINGLE_INPUT_ROOT"
    printf "split\tsource_image\tinput_dir\toutput_dir\tbenchmark_name\tsource_image_batch_size\tpatch_batch_size\tend_to_end_seconds\n" > "$MANIFEST"

    while IFS= read -r -d '' image_path; do
        image_name="$(basename "$image_path")"
        image_stem="${image_name%.*}"
        safe_stem="$(printf '%s' "$image_stem" | tr -c '[:alnum:]_.-' '_')"
        one_input_dir="$SINGLE_INPUT_ROOT/$safe_stem"
        one_output_dir="$SPLIT_SAVE_DIR/per_image/$safe_stem"
        benchmark_name="${split}_${safe_stem}_single_source_latency_source_b${SOURCE_IMAGE_BATCH_SIZE}_patch_b${PATCH_BATCH_SIZE}"

        rm -rf "$one_input_dir" "$one_output_dir"
        mkdir -p "$one_input_dir" "$one_output_dir"
        ln -s "$image_path" "$one_input_dir/$image_name"

        start_seconds="$(python - <<'PYTIME'
import time
print(time.perf_counter())
PYTIME
)"

        conda run --no-capture-output -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.run_count \
            --img_dir "$one_input_dir" \
            --img_type "$split" \
            --inf_dir "$one_output_dir" \
            --mode full \
            --batch_size "$SOURCE_IMAGE_BATCH_SIZE" \
            --source_image_batch_size "$SOURCE_IMAGE_BATCH_SIZE" \
            --patch_batch_size "$PATCH_BATCH_SIZE" \
            --benchmark_compute \
            --benchmark_name "$benchmark_name" \
            --save_inst_npy

        end_to_end_seconds="$(python - <<'PYTIME' "$start_seconds"
import sys, time
print(f"{time.perf_counter() - float(sys.argv[1]):.6f}")
PYTIME
)"
        printf "%s	%s	%s	%s	%s	%s	%s	%s\n" \
            "$split" "$image_path" "$one_input_dir" "$one_output_dir" "$benchmark_name" \
            "$SOURCE_IMAGE_BATCH_SIZE" "$PATCH_BATCH_SIZE" "$end_to_end_seconds" >> "$MANIFEST"
    done < <(find "$SPLIT_DIR" -maxdepth 1 -type f \( \
        -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o \
        -iname '*.tif' -o -iname '*.tiff' -o -iname '*.nd2' \
    \) -print0 | sort -z)
    python - <<'PY_SUMMARY' "$MANIFEST" "$SPLIT_SAVE_DIR/single_source_latency_summary.tsv"
import csv
import statistics
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
out_path = Path(sys.argv[2])
with manifest.open(newline='') as handle:
    rows = list(csv.DictReader(handle, delimiter='\t'))
seconds = [float(row['end_to_end_seconds']) for row in rows if row.get('end_to_end_seconds')]
with out_path.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, delimiter='\t', fieldnames=['n_source_images', 'mean_end_to_end_seconds_per_source_image', 'median_end_to_end_seconds_per_source_image'])
    writer.writeheader()
    writer.writerow({
        'n_source_images': len(seconds),
        'mean_end_to_end_seconds_per_source_image': f'{statistics.mean(seconds):.6f}' if seconds else '',
        'median_end_to_end_seconds_per_source_image': f'{statistics.median(seconds):.6f}' if seconds else '',
    })
print(f'Wrote single-source-image latency summary: {out_path}')
PY_SUMMARY

done

echo "Full own-model single-source-image latency sweep complete. Output root: $SAVE_DIR"
