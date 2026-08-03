#!/bin/bash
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

# CSV mode (recommended): CSV_FILE must have header
# STRATEGY,CONDA_ENV,RUN_JSON,INPUT_DIR,DATASET_NAME,INPUT_SCOPE[,BATCH_SIZES]
# Then submit one of the dedicated wrappers:
#   CSV_FILE=/path/to/generalist_benchmarks.csv sbatch benchmark_generalist_latency_from_csv.sh
#   CSV_FILE=/path/to/generalist_benchmarks.csv sbatch benchmark_generalist_oom_sweep_from_csv.sh
#
# Single-row mode is still supported by exporting STRATEGY/CONDA_ENV/RUN_JSON/
# INPUT_DIR/DATASET_NAME/INPUT_SCOPE directly before sbatch.

set -euo pipefail

COMPARISON="${COMPARISON:-both}"
BATCH_SIZES="${BATCH_SIZES:-1,2,4,8,16,32,64}"
ALLOW_CSV_BATCH_SIZES="${ALLOW_CSV_BATCH_SIZES:-0}"
WARMUP_RUNS="${WARMUP_RUNS:-0}"
REPEAT_RUNS="${REPEAT_RUNS:-1}"
CHECKPOINT="${CHECKPOINT:-best}"
STRICT_STRATEGY_CONDA_ENV="${STRICT_STRATEGY_CONDA_ENV:-1}"
REPO_DIR="${REPO_DIR:-$HOME/xavier_workspace/zf_cht_cell_counter_project}"
PY_FILE="$REPO_DIR/python/experiments/benchmark_comp/compute_benchmark_runs.py"
BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/compute_benchmarks_oom_sweep}"
LOG_DIR="${LOG_DIR:-logs}"
COPY_INPUTS="${COPY_INPUTS:-1}"
REFRESH_INPUT_COPY="${REFRESH_INPUT_COPY:-1}"
INPUT_COPY_BASE_DIR="${INPUT_COPY_BASE_DIR:-$BASE_OUTPUT_DIR/_input_copies}"
mkdir -p "$LOG_DIR" "$BASE_OUTPUT_DIR" "$INPUT_COPY_BASE_DIR"

unset LD_LIBRARY_PATH
export MPLBACKEND=Agg
unset DISPLAY

test -f "$PY_FILE" || { echo "Missing benchmark driver: $PY_FILE" >&2; exit 1; }
command -v conda >/dev/null 2>&1 || { echo "Missing conda on PATH; load/initialize conda before submitting this sbatch." >&2; exit 1; }

declare -A STRATEGY_CONDA_ENVS=(
  [cellpose-sam]="tail_label"
  [stardist]="sdst_env"
  [microsam]="micro-sam_env"
  [micro-sam]="micro-sam_env"
)

_run_in_conda_env() {
  local conda_env="$1"
  shift
  conda run --no-capture-output -n "$conda_env" "$@"
}

_preflight_conda_env() {
  local strategy="$1"
  local conda_env="$2"

  echo "[INFO] preflight conda env=${conda_env} for strategy=${strategy}"
  _run_in_conda_env "$conda_env" python - "$strategy" <<'PY'
import importlib.util
import sys

strategy = sys.argv[1].strip().lower().replace("_", "-")
print(f"[INFO] python={sys.executable}")

requirements = {
    "cellpose-sam": ["cellpose"],
    "stardist": ["stardist", "tensorflow"],
    "microsam": ["micro_sam", "micro_sam.automatic_segmentation"],
    "micro-sam": ["micro_sam", "micro_sam.automatic_segmentation"],
}

missing = []
for module_name in requirements.get(strategy, []):
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        missing.append(module_name)
        print(f"[ERROR] missing module: {module_name}")
    else:
        print(f"[INFO] module {module_name}: {spec.origin}")

if missing:
    raise SystemExit(
        "Missing required module(s) in the selected conda environment "
        f"for {strategy}: {', '.join(missing)}. "
        "For micro-SAM benchmarks, use the env that can run "
        "`python -c 'import micro_sam.automatic_segmentation'`."
    )
PY
}

_trim_field() {
  local raw="$1"
  raw="${raw%$'\r'}"
  raw="${raw#${raw%%[![:space:]]*}}"
  raw="${raw%${raw##*[![:space:]]}}"
  printf '%s' "$raw"
}

_expand_path() {
  local raw="$1"
  raw="$(_trim_field "$raw")"
  eval "printf '%s' \"$raw\""
}

_normalize_batch_sizes() {
  local raw="$1"
  printf '%s' "$raw" | tr ';|' ',,' | sed -E 's/[[:space:]]*,[[:space:]]*/,/g; s/[[:space:]]+/,/g; s/^,+//; s/,+$//; s/,+/,/g'
}

_resolve_conda_env_for_strategy() {
  local strategy="$1"
  local requested_env="$2"
  local expected_env="${STRATEGY_CONDA_ENVS[$strategy]:-}"

  if [[ -z "$requested_env" ]]; then
    if [[ -z "$expected_env" ]]; then
      echo "No CONDA_ENV provided and no default is known for strategy=${strategy}." >&2
      return 1
    fi
    printf '%s' "$expected_env"
    return 0
  fi

  if [[ "$STRICT_STRATEGY_CONDA_ENV" == "1" && -n "$expected_env" && "$requested_env" != "$expected_env" ]]; then
    echo "CONDA_ENV=${requested_env} does not match expected env ${expected_env} for strategy=${strategy}." >&2
    echo "Set STRICT_STRATEGY_CONDA_ENV=0 only if you intentionally want to override this mapping." >&2
    return 1
  fi

  printf '%s' "$requested_env"
}

_set_stardist_gpu_limit_if_needed() {
  local strategy="$1"
  if [[ "$strategy" != "stardist" ]]; then
    unset STARDIST_GPU_MEMORY_LIMIT_MB || true
    return 0
  fi
  local physical_total_mib reference_total_mib
  physical_total_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  reference_total_mib="${STARDIST_GPU_REFERENCE_TOTAL_MB:-48000}"
  if [[ -z "$physical_total_mib" ]]; then
    echo "[WARN] Could not query GPU memory for StarDist; using reference total ${reference_total_mib} MB." >&2
  fi
  if ! [[ "$reference_total_mib" =~ ^[0-9]+$ && "$reference_total_mib" -gt 0 ]]; then
    echo "[WARN] Invalid STARDIST_GPU_REFERENCE_TOTAL_MB=${reference_total_mib}; leaving STARDIST_GPU_MEMORY_LIMIT_MB unset." >&2
    unset STARDIST_GPU_MEMORY_LIMIT_MB || true
    return 0
  fi
  export STARDIST_GPU_MEMORY_LIMIT_MB="$(( reference_total_mib * 8 / 10 ))"
  echo "[INFO] StarDist GPU memory limit set to ${STARDIST_GPU_MEMORY_LIMIT_MB} MB (80% of ${reference_total_mib} MB reference; physical GPU reports ${physical_total_mib:-unknown} MB)."
}

_prepare_input_dir() {
  local source_dir="$1"
  local strategy="$2"
  local dataset_name="$3"
  local input_scope="$4"

  if [[ "$COPY_INPUTS" != "1" ]]; then
    printf '%s' "$source_dir"
    return 0
  fi

  local copy_dir="$INPUT_COPY_BASE_DIR/${strategy}/${dataset_name}/${input_scope}/${COMPARISON}"
  mkdir -p "$copy_dir"
  if [[ "$REFRESH_INPUT_COPY" == "1" ]]; then
    find "$copy_dir" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
  fi

  echo "[INFO] copying INPUT_DIR to benchmark work dir: ${source_dir} -> ${copy_dir}" >&2
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete "${source_dir%/}/" "${copy_dir%/}/"
  else
    cp -a "${source_dir%/}/." "$copy_dir/"
  fi
  printf '%s' "$copy_dir"
}

_run_one_row() {
  local strategy="$1"
  local conda_env="$2"
  local run_json="$3"
  local input_dir="$4"
  local dataset_name="$5"
  local input_scope="$6"
  local row_batch_sizes="${7:-}"

  strategy="$(_expand_path "$strategy")"
  strategy="${strategy//_/-}"
  if [[ -z "$strategy" || "$strategy" == \#* ]]; then
    return 0
  fi
  conda_env="$(_expand_path "$conda_env")"
  if ! conda_env="$(_resolve_conda_env_for_strategy "$strategy" "$conda_env")"; then
    echo "[WARN] conda env resolution failed; skipping row: strategy=${strategy}, requested_env=${conda_env}" >&2
    return 0
  fi
  run_json="$(_expand_path "$run_json")"
  input_dir="$(_expand_path "$input_dir")"
  dataset_name="$(_expand_path "$dataset_name")"
  input_scope="$(_expand_path "$input_scope")"
  row_batch_sizes="$(_expand_path "$row_batch_sizes")"
  row_batch_sizes="$(_normalize_batch_sizes "$row_batch_sizes")"
  local effective_batch_sizes="$BATCH_SIZES"
  if [[ "$ALLOW_CSV_BATCH_SIZES" == "1" && -n "$row_batch_sizes" ]]; then
    effective_batch_sizes="$row_batch_sizes"
  fi
  if [[ "$COMPARISON" == "throughput" && "$strategy" == "stardist" ]]; then
    echo "[INFO] strategy=${strategy} interprets BATCH_SIZES as StarDist n_tiles multipliers around model._guess_n_tiles(img)."
  fi

  local output_dir="${OUTPUT_DIR:-$BASE_OUTPUT_DIR/${strategy}/${dataset_name}/${input_scope}/${COMPARISON}}"
  mkdir -p "$output_dir"
  local run_input_dir
  run_input_dir="$(_prepare_input_dir "$input_dir" "$strategy" "$dataset_name" "$input_scope")"

  echo "[INFO] strategy=${strategy} conda_env=${conda_env} dataset=${dataset_name} scope=${input_scope} comparison=${COMPARISON}"
  echo "[INFO] original_input_dir=${input_dir}"
  echo "[INFO] run_input_dir=${run_input_dir}"
  echo "[INFO] output_dir=${output_dir}"
  echo "[INFO] batch_sizes=${effective_batch_sizes}"

  _set_stardist_gpu_limit_if_needed "$strategy"

  if ! _preflight_conda_env "$strategy" "$conda_env"; then
    echo "[WARN] conda preflight failed; skipping row: strategy=${strategy}, env=${conda_env}, dataset=${dataset_name}, scope=${input_scope}" >&2
    return 0
  fi

  if ! _run_in_conda_env "$conda_env" python "$PY_FILE" \
    --strategy "$strategy" \
    --run_json "$run_json" \
    --input_dir "$run_input_dir" \
    --output_dir "$output_dir" \
    --dataset_name "$dataset_name" \
    --input_scope "$input_scope" \
    --comparison "$COMPARISON" \
    --batch_sizes "$effective_batch_sizes" \
    --checkpoint "$CHECKPOINT" \
    --warmup_runs "$WARMUP_RUNS" \
    --repeat_runs "$REPEAT_RUNS"; then
    echo "[WARN] benchmark failed; skipping row: strategy=${strategy}, dataset=${dataset_name}, scope=${input_scope}" >&2
    return 0
  fi
}

if [[ -n "${CSV_FILE:-}" ]]; then
  CSV_FILE="$(_expand_path "$CSV_FILE")"
  echo "[INFO] running CSV benchmark plan: $CSV_FILE"
  python - "$CSV_FILE" <<'PY' | while IFS=$'\t' read -r STRATEGY CONDA_ENV RUN_JSON INPUT_DIR DATASET_NAME INPUT_SCOPE ROW_BATCH_SIZES; do
import csv
import sys
fields = ["STRATEGY", "CONDA_ENV", "RUN_JSON", "INPUT_DIR", "DATASET_NAME", "INPUT_SCOPE", "BATCH_SIZES"]
with open(sys.argv[1], newline="") as handle:
    reader = csv.DictReader(handle)
    missing = [field for field in fields[:6] if field not in (reader.fieldnames or [])]
    if missing:
        raise SystemExit(f"CSV_FILE is missing required column(s): {', '.join(missing)}")
    for row in reader:
        print("\t".join((row.get(field) or "") for field in fields))
PY
    _run_one_row "$STRATEGY" "$CONDA_ENV" "$RUN_JSON" "$INPUT_DIR" "$DATASET_NAME" "$INPUT_SCOPE" "$ROW_BATCH_SIZES"
  done
else
  _run_one_row \
    "${STRATEGY:?Set STRATEGY or CSV_FILE}" \
    "${CONDA_ENV:?Set CONDA_ENV or CSV_FILE}" \
    "${RUN_JSON:?Set RUN_JSON or CSV_FILE}" \
    "${INPUT_DIR:?Set INPUT_DIR or CSV_FILE}" \
    "${DATASET_NAME:?Set DATASET_NAME or CSV_FILE}" \
    "${INPUT_SCOPE:-patches}"
fi
