#!/usr/bin/env bash
#SBATCH --job-name=gen_compute
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Benchmark dir_image_proc_cht CHT localization/rotation preprocessing with
# GPU, auto, and CPU modes for one source directory at a time.
#
# The script builds a fresh symlinked input directory under BENCH_ROOT so the
# benchmark never writes crop/patch artifacts into BENCH_SOURCE_DIR.
#
# Submit after setting BENCH_SOURCE_DIR, or override any variable below.
# IMPORTANT: multiple --export values must be comma-separated with no spaces;
# otherwise sbatch interprets the next NAME=value token as the script filename.
#   sbatch --export=ALL,BENCH_SOURCE_DIR=/path/to/full_img_split/train,BENCH_ROOT=/path/to/bench_out \
#     python/experiments/in_lab_shell/own_methods/benchmark_cht_preproc_modes.sh

set -euo pipefail

export ZF_DISABLE_NVML=1

REPO="${REPO:-/workspace/xavier_workspace/cellpose_r_modeling}"
SRC="$REPO/python/zf_cht_cell_counter/src"
CONDA_ENV="${CONDA_ENV:-zf_cht_cell_counter_test}"

# Source directory must contain raw model inputs and matching *_mask.png or
# *_mask.npy CHT masks. Optional *_seg.npy files are linked when present.
BENCH_SOURCE_DIR="${BENCH_SOURCE_DIR:-$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/gfp_runx1/all_img_split/validation}"
BENCH_ROOT="${BENCH_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}/cht_preproc_bench_${SLURM_JOB_ID:-local}}"
# 0 means benchmark every input image in BENCH_SOURCE_DIR; set a positive number
# for a quicker smoke run without modifying the original directory.
BENCH_MAX_IMAGES="${BENCH_MAX_IMAGES:-0}"
BENCH_PATCH_HEIGHT="${BENCH_PATCH_HEIGHT:-512}"
# Empty means let dir_image_proc_cht infer the max CHT dimension for the directory.
BENCH_CHT_FINAL_DIM="${BENCH_CHT_FINAL_DIM:-}"
# A compact matrix: explicit GPU stays single-worker; auto uses the code's
# heuristic; CPU includes serial plus modest worker counts for the 12 CPU task.
BENCH_MATRIX="${BENCH_MATRIX:-gpu:1 auto:auto cpu:1 cpu:2 cpu:4 cpu:8 cpu:auto}"
BENCH_WRITE_CROP_AND_ROTATED="${BENCH_WRITE_CROP_AND_ROTATED:-0}"
BENCH_WRITE_PATCH_FILES="${BENCH_WRITE_PATCH_FILES:-0}"

# conda run starts a child process; explicitly export benchmark settings so
# the embedded Python process can read them through os.environ.
export BENCH_SOURCE_DIR BENCH_ROOT BENCH_MAX_IMAGES BENCH_PATCH_HEIGHT
export BENCH_CHT_FINAL_DIM BENCH_MATRIX
export BENCH_WRITE_CROP_AND_ROTATED BENCH_WRITE_PATCH_FILES

unset LD_LIBRARY_PATH
mkdir -p "${SLURM_SUBMIT_DIR:-$PWD}/logs" "$BENCH_ROOT"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

if [ ! -d "$BENCH_SOURCE_DIR" ]; then
  echo "ERROR: BENCH_SOURCE_DIR does not exist: $BENCH_SOURCE_DIR" >&2
  exit 1
fi

cd "$SRC"

echo "Benchmark root: $BENCH_ROOT"
echo "Source dir:     $BENCH_SOURCE_DIR"
echo "Max images:     $BENCH_MAX_IMAGES"
echo "Matrix:         $BENCH_MATRIX"
echo "CPUs/task:      ${SLURM_CPUS_PER_TASK:-unknown}"
echo "CUDA devices:   ${CUDA_VISIBLE_DEVICES:-unset}"

conda run --no-capture-output -n "$CONDA_ENV" python -u - <<'PY'
import csv
import os
import shutil
import time
from pathlib import Path

from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import _collect_model_input_paths

source_dir = Path(os.environ["BENCH_SOURCE_DIR"]).expanduser().resolve()
bench_root = Path(os.environ["BENCH_ROOT"]).expanduser().resolve()
max_images = int(os.environ.get("BENCH_MAX_IMAGES", "0"))
patch_height = int(os.environ.get("BENCH_PATCH_HEIGHT", "512"))
cht_final_dim_env = os.environ.get("BENCH_CHT_FINAL_DIM", "").strip()
cht_final_dim = int(cht_final_dim_env) if cht_final_dim_env else None
write_crop_and_rotated = os.environ.get("BENCH_WRITE_CROP_AND_ROTATED", "0").strip().lower() in {"1", "true", "yes", "y"}
write_patch_files = os.environ.get("BENCH_WRITE_PATCH_FILES", "0").strip().lower() in {"1", "true", "yes", "y"}
bench_matrix = [tuple(item.split(":", 1)) for item in os.environ["BENCH_MATRIX"].split()]

inputs = _collect_model_input_paths(source_dir)
if not inputs:
    raise SystemExit(f"No model input images found in {source_dir}")
if max_images > 0:
    inputs = inputs[:max_images]

bench_input_dir = bench_root / "input_dir_symlinked"
bench_input_dir.mkdir(parents=True, exist_ok=True)

def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)

for img in inputs:
    img_path = Path(img)
    base = img_path.with_suffix("")
    link_or_copy(img_path, bench_input_dir / img_path.name)
    for suffix in ("_mask.png", "_mask.npy", "_seg.npy"):
        sidecar = Path(str(base) + suffix)
        if sidecar.exists():
            link_or_copy(sidecar, bench_input_dir / sidecar.name)

n_images = len(_collect_model_input_paths(bench_input_dir))
if n_images == 0:
    raise SystemExit(f"No benchmark input images were linked into {bench_input_dir}")

print(f"Linked {n_images} benchmark images into {bench_input_dir}", flush=True)
print(f"Running {len(bench_matrix)} mode/worker combinations: {bench_matrix}", flush=True)

results_path = bench_root / "dir_image_proc_cht_benchmark.csv"
with results_path.open("w", newline="") as fh:
    writer = csv.DictWriter(
        fh,
        fieldnames=[
            "source_dir", "bench_input_dir", "gpu_mode", "worker_count", "n_images",
            "seconds", "seconds_per_image", "patch_height", "cht_final_dim", "roi_rows",
            "write_crop_and_rotated", "write_patch_files",
        ],
    )
    writer.writeheader()

    for gpu_mode, worker_count in bench_matrix:
        out_root = bench_root / "runs" / f"{gpu_mode}_w{worker_count}"
        crop_dir = out_root / "crop_and_rotated"
        patch_dir = out_root / "patches"
        out_root.mkdir(parents=True, exist_ok=True)

        if gpu_mode == "gpu":
            gpu_enabled = True
        elif gpu_mode == "cpu":
            gpu_enabled = False
        elif gpu_mode == "auto":
            gpu_enabled = "auto"
        else:
            raise ValueError(f"Unknown gpu_mode={gpu_mode!r}")

        print(f"RUN gpu_mode={gpu_mode} worker_count={worker_count} n={n_images}", flush=True)
        t0 = time.perf_counter()
        ph, cfd, roi_df = dir_image_proc_cht(
            root_dir=bench_input_dir,
            cht_train_dir=crop_dir,
            patch_dir=patch_dir,
            patch_height=patch_height,
            cht_final_dim=cht_final_dim,
            print_img=False,
            create_weight_maps=False,
            rotation_marigin=None,
            aug_type="original",
            rgb_to_grey="rgb",
            gpu_enabled=gpu_enabled,
            cht_worker_count=worker_count,
            write_patch_files=write_patch_files,
            write_crop_and_rotated=write_crop_and_rotated,
        )
        seconds = time.perf_counter() - t0
        row = {
            "source_dir": str(source_dir),
            "bench_input_dir": str(bench_input_dir),
            "gpu_mode": gpu_mode,
            "worker_count": worker_count,
            "n_images": n_images,
            "seconds": f"{seconds:.3f}",
            "seconds_per_image": f"{(seconds / max(n_images, 1)):.3f}",
            "patch_height": ph,
            "cht_final_dim": cfd,
            "roi_rows": 0 if roi_df is None else len(roi_df),
            "write_crop_and_rotated": int(write_crop_and_rotated),
            "write_patch_files": int(write_patch_files),
        }
        writer.writerow(row)
        fh.flush()
        print(f"DONE {row}", flush=True)

print(f"Wrote benchmark CSV: {results_path}", flush=True)
PY

RESULTS_CSV="$BENCH_ROOT/dir_image_proc_cht_benchmark.csv"
if [ ! -s "$RESULTS_CSV" ]; then
  echo "ERROR: benchmark did not create a non-empty CSV: $RESULTS_CSV" >&2
  exit 1
fi
RESULT_LINES=$(wc -l < "$RESULTS_CSV")
if [ "$RESULT_LINES" -le 1 ]; then
  echo "ERROR: benchmark CSV has no result rows: $RESULTS_CSV" >&2
  exit 1
fi

echo "Benchmark complete. Results: $RESULTS_CSV"
echo "Result rows: $((RESULT_LINES - 1))"
