#!/bin/bash
#SBATCH --job-name=preproc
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

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
CONDA_ENV="${CONDA_ENV:-zf_cht_cell_counter_test}"

# Source directory must contain raw model inputs and matching *_mask.png or
# *_mask.npy CHT masks. Optional *_seg.npy files are linked when present.
# For multiple datasets, set BENCH_MANIFEST_CSV to a CSV with columns:
# SOURCE_DIR, DATASET, and GEOM_CONFIG (legacy typo GEOM_COFIG is also accepted).
BENCH_SOURCE_DIR="${BENCH_SOURCE_DIR:-$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/combined/all_img_split/validation}"
BENCH_DATASET="${BENCH_DATASET:-single_dataset}"
BENCH_GEOM_CONFIG="${BENCH_GEOM_CONFIG:-}"
BENCH_MANIFEST_CSV="${BENCH_MANIFEST_CSV:-}"
BENCH_ROOT="${BENCH_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}/cht_preproc_bench_${SLURM_JOB_ID:-local}}"
# 0 means benchmark every input image in BENCH_SOURCE_DIR; set a positive number
# for a quicker smoke run without modifying the original directory.
BENCH_MAX_IMAGES="${BENCH_MAX_IMAGES:-0}"
BENCH_PATCH_HEIGHT="${BENCH_PATCH_HEIGHT:-}"
# Empty means let dir_image_proc_cht infer dimensions or read them from BENCH_GEOM_CONFIG.
BENCH_CHT_FINAL_DIM="${BENCH_CHT_FINAL_DIM:-}"
# A compact matrix: explicit GPU stays single-worker; auto uses the code's
# heuristic; CPU includes serial plus modest worker counts for the 12 CPU task.
BENCH_MATRIX="${BENCH_MATRIX:-gpu:1 auto:auto cpu:1 cpu:2 cpu:4 cpu:8 cpu:auto}"
BENCH_WRITE_CROP_AND_ROTATED="${BENCH_WRITE_CROP_AND_ROTATED:-0}"
BENCH_WRITE_PATCH_FILES="${BENCH_WRITE_PATCH_FILES:-0}"

# conda run starts a child process; explicitly export benchmark settings so
# the embedded Python process can read them through os.environ.
export BENCH_SOURCE_DIR BENCH_DATASET BENCH_GEOM_CONFIG BENCH_MANIFEST_CSV
export BENCH_ROOT BENCH_MAX_IMAGES BENCH_PATCH_HEIGHT
export BENCH_CHT_FINAL_DIM BENCH_MATRIX
export BENCH_WRITE_CROP_AND_ROTATED BENCH_WRITE_PATCH_FILES

unset LD_LIBRARY_PATH
mkdir -p "${SLURM_SUBMIT_DIR:-$PWD}/logs" "$BENCH_ROOT"

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

if [ -n "$BENCH_MANIFEST_CSV" ]; then
  if [ ! -f "$BENCH_MANIFEST_CSV" ]; then
    echo "ERROR: BENCH_MANIFEST_CSV does not exist: $BENCH_MANIFEST_CSV" >&2
    exit 1
  fi
elif [ ! -d "$BENCH_SOURCE_DIR" ]; then
  echo "ERROR: BENCH_SOURCE_DIR does not exist: $BENCH_SOURCE_DIR" >&2
  exit 1
fi

cd "$SRC"

echo "Benchmark root: $BENCH_ROOT"
echo "Source dir:     $BENCH_SOURCE_DIR"
echo "Dataset:        $BENCH_DATASET"
echo "Geom config:    ${BENCH_GEOM_CONFIG:-none}"
echo "Manifest CSV:   ${BENCH_MANIFEST_CSV:-none}"
echo "Max images:     $BENCH_MAX_IMAGES"
echo "Matrix:         $BENCH_MATRIX"
echo "CPUs/task:      ${SLURM_CPUS_PER_TASK:-unknown}"
echo "CUDA devices:   ${CUDA_VISIBLE_DEVICES:-unset}"

conda run --no-capture-output -n "$CONDA_ENV" python -u - <<'PY'
import csv
import os
import re
import shutil
import time
from pathlib import Path

from zf_cht_cell_counter.preproc.cht_patching import dir_image_proc_cht
from zf_cht_cell_counter.utils.file_io import _collect_model_input_paths

bench_root = Path(os.environ["BENCH_ROOT"]).expanduser().resolve()
max_images = int(os.environ.get("BENCH_MAX_IMAGES", "0"))
patch_height_env = os.environ.get("BENCH_PATCH_HEIGHT", "").strip()
default_patch_height = int(patch_height_env) if patch_height_env else None
cht_final_dim_env = os.environ.get("BENCH_CHT_FINAL_DIM", "").strip()
default_cht_final_dim = int(cht_final_dim_env) if cht_final_dim_env else None
write_crop_and_rotated = os.environ.get("BENCH_WRITE_CROP_AND_ROTATED", "0").strip().lower() in {"1", "true", "yes", "y"}
write_patch_files = os.environ.get("BENCH_WRITE_PATCH_FILES", "0").strip().lower() in {"1", "true", "yes", "y"}
bench_matrix = [tuple(item.split(":", 1)) for item in os.environ["BENCH_MATRIX"].split()]

def clean_dataset_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return cleaned.strip("._") or "dataset"


def manifest_rows():
    manifest = os.environ.get("BENCH_MANIFEST_CSV", "").strip()
    if not manifest:
        yield {
            "SOURCE_DIR": os.environ["BENCH_SOURCE_DIR"],
            "DATASET": os.environ.get("BENCH_DATASET", "single_dataset"),
            "GEOM_CONFIG": os.environ.get("BENCH_GEOM_CONFIG", ""),
        }
        return
    with Path(manifest).expanduser().open("r", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"SOURCE_DIR", "DATASET"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"BENCH_MANIFEST_CSV missing columns: {sorted(missing)}")
        for row in reader:
            geom_config = (row.get("GEOM_CONFIG") or row.get("GEOM_COFIG") or "").strip()
            yield {
                "SOURCE_DIR": row["SOURCE_DIR"],
                "DATASET": row["DATASET"],
                "GEOM_CONFIG": geom_config,
            }

def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)

def prepare_input_dir(source_dir: Path, dataset_root: Path):
    inputs = _collect_model_input_paths(source_dir)
    if not inputs:
        raise SystemExit(f"No model input images found in {source_dir}")
    if max_images > 0:
        inputs = inputs[:max_images]

    bench_input_dir = dataset_root / "input_dir_symlinked"
    bench_input_dir.mkdir(parents=True, exist_ok=True)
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
    return bench_input_dir, n_images


all_results_path = bench_root / "dir_image_proc_cht_benchmark.csv"
fieldnames = [
    "dataset", "source_dir", "geom_config", "bench_input_dir", "gpu_mode", "worker_count", "n_images",
    "seconds", "seconds_per_image", "patch_height", "cht_final_dim", "roi_rows",
    "write_crop_and_rotated", "write_patch_files",
]
with all_results_path.open("w", newline="") as all_fh:
    all_writer = csv.DictWriter(all_fh, fieldnames=fieldnames)
    all_writer.writeheader()

        for spec in manifest_rows():
            source_dir = Path(os.path.expandvars(spec["SOURCE_DIR"])).expanduser().resolve()

            if not source_dir.is_dir():
                raise SystemExit(
                    f"SOURCE_DIR does not exist for dataset {spec['DATASET']!r}: {source_dir}"
                )
        dataset = clean_dataset_name(spec["DATASET"])
        geom_config_raw = spec.get("GEOM_CONFIG", "").strip()

        geom_config = (
            str(Path(os.path.expandvars(geom_config_raw)).expanduser().resolve())
            if geom_config_raw
            else None
        )
        dataset_root = bench_root / dataset
        dataset_root.mkdir(parents=True, exist_ok=True)
        bench_input_dir, n_images = prepare_input_dir(source_dir, dataset_root)
        dataset_results_path = dataset_root / "dir_image_proc_cht_benchmark.csv"

        print(f"Linked {n_images} benchmark images into {bench_input_dir}", flush=True)
        print(f"Running {len(bench_matrix)} mode/worker combinations for {dataset}: {bench_matrix}", flush=True)

        with dataset_results_path.open("w", newline="") as dataset_fh:
            dataset_writer = csv.DictWriter(dataset_fh, fieldnames=fieldnames)
            dataset_writer.writeheader()
            for gpu_mode, worker_count in bench_matrix:
                out_root = dataset_root / "runs" / f"{gpu_mode}_w{worker_count}"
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

                print(f"RUN dataset={dataset} gpu_mode={gpu_mode} worker_count={worker_count} n={n_images}", flush=True)
                t0 = time.perf_counter()
                ph, cfd, roi_df = dir_image_proc_cht(
                    root_dir=bench_input_dir,
                    cht_train_dir=crop_dir,
                    patch_dir=patch_dir,
                    patch_height=default_patch_height,
                    cht_final_dim=default_cht_final_dim,
                    geom_config=geom_config,
                    geom_dataset_name=spec["DATASET"],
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
                    "dataset": dataset,
                    "source_dir": str(source_dir),
                    "geom_config": geom_config or "",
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
                dataset_writer.writerow(row)
                dataset_fh.flush()
                all_writer.writerow(row)
                all_fh.flush()
                print(f"DONE {row}", flush=True)
        print(f"Wrote dataset benchmark CSV: {dataset_results_path}", flush=True)

print(f"Wrote benchmark CSV: {all_results_path}", flush=True)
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
