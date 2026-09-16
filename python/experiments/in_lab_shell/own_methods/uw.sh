#!/usr/bin/env bash
#SBATCH --job-name=uw
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
SRC="$(dirname "$REPO")/zf_cht_cell_counter/src"
CONDA_ENV="zf_cht_cell_counter_test"

JSON_DIR="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/uw_images/full_sweep_upd/configs"
RESULTS_ROOT="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/uw_images/full_sweep_upd/shot_results_upd"
TAIL_PARALLEL=2
HSPC_PARALLEL=4
export ZF_DEBUG_MODEL_INPUT_COLLECTION=1

# Optional comma-separated basenames (without .json) to skip.
# Example:
#   export SKIP_CHT_COMBOS="combo_a_tail,combo_b_tail"
#   export SKIP_HSPC_COMBOS="combo_c_hspc"
SKIP_CHT_COMBOS="${SKIP_CHT_COMBOS:-}"
SKIP_HSPC_COMBOS="${SKIP_HSPC_COMBOS:-}"
# Optional comma-separated scale values to run (e.g. "2" or "2,4").
# Matches basenames like k_2_tail / cb_2_hspc / none_2_tail.
RUN_ONLY_SCALES="${RUN_ONLY_SCALES:-}"
# Optional comma-separated LR key suffixes to run (e.g. "lr3em05" or "lr3em05,lr1em05").
# Empty means run all LRs and also run configs without an LR suffix.
RUN_ONLY_LRS="${RUN_ONLY_LRS:-}"

while (($# > 0)); do
  case "$1" in
    SKIP_CHT_COMBOS)
      [ $# -ge 2 ] || { echo "ERROR: missing value for SKIP_CHT_COMBOS" >&2; exit 2; }
      SKIP_CHT_COMBOS="$2"
      shift 2
      ;;
    SKIP_HSPC_COMBOS)
      [ $# -ge 2 ] || { echo "ERROR: missing value for SKIP_HSPC_COMBOS" >&2; exit 2; }
      SKIP_HSPC_COMBOS="$2"
      shift 2
      ;;
    SKIP_CHT_COMBOS=*)
      SKIP_CHT_COMBOS="${1#*=}"
      shift
      ;;
    SKIP_HSPC_COMBOS=*)
      SKIP_HSPC_COMBOS="${1#*=}"
      shift
      ;;
    RUN_ONLY_SCALES)
      [ $# -ge 2 ] || { echo "ERROR: missing value for RUN_ONLY_SCALES" >&2; exit 2; }
      RUN_ONLY_SCALES="$2"
      shift 2
      ;;
    RUN_ONLY_SCALES=*)
      RUN_ONLY_SCALES="${1#*=}"
      shift
      ;;
    RUN_ONLY_LRS)
      [ $# -ge 2 ] || { echo "ERROR: missing value for RUN_ONLY_LRS" >&2; exit 2; }
      RUN_ONLY_LRS="$2"
      shift 2
      ;;
    RUN_ONLY_LRS=*)
      RUN_ONLY_LRS="${1#*=}"
      shift
      ;;
    JSON_DIR)
      [ $# -ge 2 ] || { echo "ERROR: missing value for JSON_DIR" >&2; exit 2; }
      JSON_DIR="$2"
      shift 2
      ;;
    JSON_DIR=*)
      JSON_DIR="${1#*=}"
      shift
      ;;
    RESULTS_ROOT)
      [ $# -ge 2 ] || { echo "ERROR: missing value for RESULTS_ROOT" >&2; exit 2; }
      RESULTS_ROOT="$2"
      shift 2
      ;;
    RESULTS_ROOT=*)
      RESULTS_ROOT="${1#*=}"
      shift
      ;;
    *)
      echo "ERROR: unsupported argument '$1'" >&2
      echo "Usage: sbatch uw.sh [SKIP_CHT_COMBOS value] [SKIP_HSPC_COMBOS value] [RUN_ONLY_SCALES value] [RUN_ONLY_LRS value]" >&2
      echo "   or: sbatch uw.sh [SKIP_CHT_COMBOS=value] [SKIP_HSPC_COMBOS=value] [RUN_ONLY_SCALES=value] [RUN_ONLY_LRS=value] [JSON_DIR=path] [RESULTS_ROOT=path]" >&2      exit 2
  esac
done

unset LD_LIBRARY_PATH
export ZF_DISABLE_NVML=1
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

if [ ! -d "$JSON_DIR" ]; then
  echo "ERROR: JSON_DIR does not exist: $JSON_DIR" >&2
  exit 1
fi

mkdir -p "$RESULTS_ROOT"/tail "$RESULTS_ROOT"/hspc
cd "$SRC"
echo "Using JSON_DIR=$JSON_DIR"
echo "Using RESULTS_ROOT=$RESULTS_ROOT"

run_config () {
  local cfg="$1"
  local out_dir="$2"
  local base summary
  base="$(basename "$cfg" .json)"
  summary="$out_dir/${base}_summary.csv"

  echo "[$(date)] START $base"
  conda run -n "$CONDA_ENV" python -m zf_cht_cell_counter.cli.sweep_train_splits \
    --config "$cfg" \
    --summary_csv "$summary"
  echo "[$(date)] DONE  $base"
}

run_group () {
  local pattern="$1"
  local max_parallel="$2"
  local out_dir="$3"
  local label="$4"
  local skip_csv="${5:-}"
  local only_scales_csv="${6:-}"
  local only_lrs_csv="${7:-}"

  local -a cfgs=()
  mapfile -t cfgs < <(find "$JSON_DIR" -maxdepth 1 -type f -name "$pattern" | sort)

  if [ -n "$skip_csv" ]; then
    local -A skip_set=()
    local item base
    IFS=',' read -r -a items <<< "$skip_csv"
    for item in "${items[@]}"; do
      item="${item//[[:space:]]/}"
      [ -n "$item" ] && skip_set["$item"]=1
    done

    local -a filtered=()
    for cfg in "${cfgs[@]}"; do
      base="$(basename "$cfg" .json)"
      if [ -n "${skip_set[$base]:-}" ]; then
        echo "[$label] SKIP $base"
        continue
      fi
      filtered+=("$cfg")
    done
    cfgs=("${filtered[@]}")
  fi

  if [ -n "$only_scales_csv" ]; then
    local -A allowed_scales=()
    local item base
    IFS=',' read -r -a items <<< "$only_scales_csv"
    for item in "${items[@]}"; do
      item="${item//[[:space:]]/}"
      [ -n "$item" ] && allowed_scales["$item"]=1
    done

    local -a filtered=()
    local scale
    for cfg in "${cfgs[@]}"; do
      base="$(basename "$cfg" .json)"
      scale="$(awk -F'_' '{print $2}' <<< "$base")"
      if [ -z "${allowed_scales[$scale]:-}" ]; then
        echo "[$label] FILTER $base (scale=$scale not in RUN_ONLY_SCALES)"
        continue
      fi
      filtered+=("$cfg")
    done
    cfgs=("${filtered[@]}")
  fi

  if [ "${#cfgs[@]}" -eq 0 ]; then
    echo "[$label] No configs found for pattern: $pattern"
    return 0
  fi

  if [ -n "$only_lrs_csv" ]; then
    local -A allowed_lrs=()
    local item base lr_key
    IFS=',' read -r -a items <<< "$only_lrs_csv"
    for item in "${items[@]}"; do
      item="${item//[[:space:]]/}"
      [ -n "$item" ] && allowed_lrs["$item"]=1
    done

    local -a filtered=()
    for cfg in "${cfgs[@]}"; do
      base="$(basename "$cfg" .json)"
      lr_key=""
      if [[ "$base" =~ _(lr[0-9]+e[m]?[0-9]+)_(tail|hspc)$ ]]; then
        lr_key="${BASH_REMATCH[1]}"
      fi
      if [ -z "$lr_key" ] || [ -z "${allowed_lrs[$lr_key]:-}" ]; then
        echo "[$label] FILTER $base (lr=${lr_key:-none} not in RUN_ONLY_LRS)"
        continue
      fi
      filtered+=("$cfg")
    done
    cfgs=("${filtered[@]}")
  fi

  echo "[$label] Found ${#cfgs[@]} configs, running max $max_parallel in parallel"

  local -a pids=()
  local running=0
  local failed=0

  for cfg in "${cfgs[@]}"; do
    run_config "$cfg" "$out_dir" &
    pids+=($!)
    ((running+=1))

    if (( running >= max_parallel )); then
      if ! wait "${pids[0]}"; then
        ((failed+=1))
      fi
      pids=("${pids[@]:1}")
      ((running-=1))
    fi
  done

  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      ((failed+=1))
    fi
  done

  if (( failed > 0 )); then
    echo "[$label] Completed with $failed failed run(s)."
    return 1
  fi

  echo "[$label] Completed successfully."
  return 0
}

echo "=== Stage 1: CHT tail configs ==="
run_group "*_tail.json" "$TAIL_PARALLEL" "$RESULTS_ROOT/tail" "TAIL" "$SKIP_CHT_COMBOS" "$RUN_ONLY_SCALES" "$RUN_ONLY_LRS"

echo "=== Stage 2: HSPC configs ==="
run_group "*_hspc.json" "$HSPC_PARALLEL" "$RESULTS_ROOT/hspc" "HSPC" "$SKIP_HSPC_COMBOS" "$RUN_ONLY_SCALES" "$RUN_ONLY_LRS"
echo "All stages complete."
