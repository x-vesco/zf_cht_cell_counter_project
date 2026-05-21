#!/usr/bin/env bash
#SBATCH --job-name=uw
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

LOG_DIR="${SLURM_SUBMIT_DIR:-$PWD}/logs"
mkdir -p "$LOG_DIR"

REPO="/workspace/xavier_workspace/cellpose_r_modeling"
SRC="$REPO/python/zf_cht_cell_counter/src"
CONDA_ENV="zf_cht_cell_counter_test"

JSON_DIR="$HOME//network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/output/own_lab_sweep/uw_images/full_sweep/configs"
RESULTS_ROOT="$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/configs/shot_results"
TAIL_PARALLEL=2
HSPC_PARALLEL=5

unset LD_LIBRARY_PATH
export ZF_DISABLE_NVML=1
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: 'conda' is not on PATH in this sbatch environment." >&2
  exit 1
fi

mkdir -p "$RESULTS_ROOT"/tail "$RESULTS_ROOT"/hspc
cd "$SRC"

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

  mapfile -t cfgs < <(find "$JSON_DIR" -maxdepth 1 -type f -name "$pattern" | sort)

  if [ "${#cfgs[@]}" -eq 0 ]; then
    echo "[$label] No configs found for pattern: $pattern"
    return 0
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
run_group "*_tail.json" "$TAIL_PARALLEL" "$RESULTS_ROOT/tail" "TAIL"

echo "=== Stage 2: HSPC configs ==="
run_group "*_hspc.json" "$HSPC_PARALLEL" "$RESULTS_ROOT/hspc" "HSPC"

echo "All stages complete."
