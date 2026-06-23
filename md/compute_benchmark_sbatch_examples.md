# Compute benchmark sbatch and CLI examples

## How the existing inference sbatches map to compute benchmarking

The current inference sbatches in `python/experiments/in_lab_shell/inference/` are mostly parameter sweeps:

- Cellpose-SAM: `cpsam_inf.sh`, `cs_cpsam_inf.sh`, and `val_cpsam_inf.sh` call `python/experiments/cellpose_sam/sweep_cpsam_inference.py`.
- StarDist: `stardist_inf.sh`, `cs_sd_inf.sh`, `sing_cs_sd_inf.sh`, and `val_sd_inf.sh` call `python/experiments/stardist/sweep_inference_stardist.py`.
- micro-SAM: `ms_inf.sh`, `ms_cs_inf.sh`, and `val_ms_inf.sh` call `python/experiments/micro_sam/sweep_ms_inference.py`.

Those scripts are best kept for model/parameter selection. For compute tables, submit the added `benchmark_generalist_compute_template.sh` after choosing the model/run JSON and the preprocessing scope to time. It runs both requested modes by default:

1. **Main**: `batch_size=1` latency, with final `*_inst.npy` count CSV writing included.
2. **Supplementary**: batch-size sweep `1,2,4,8,16,32,64`, stopping at OOM and exporting the fastest stable row.

## Generalist sbatch examples

Cellpose-SAM on CHT-derived patches:

```bash
STRATEGY=cellpose-sam \
CONDA_ENV=tail_label \
RUN_JSON=/path/to/cellpose_sam/run_config.json \
INPUT_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/crop_by_cht/test \
DATASET_NAME=chem_screen \
INPUT_SCOPE=cht \
sbatch python/experiments/in_lab_shell/inference/benchmark_generalist_compute_template.sh
```

StarDist on the same preprocessing scope:

```bash
STRATEGY=stardist \
CONDA_ENV=sdst_env \
RUN_JSON=/path/to/stardist/run_config.json \
INPUT_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/crop_by_cht/test \
DATASET_NAME=chem_screen \
INPUT_SCOPE=cht \
sbatch python/experiments/in_lab_shell/inference/benchmark_generalist_compute_template.sh
```

micro-SAM on patch inputs:

```bash
STRATEGY=microsam \
CONDA_ENV=micro-sam_env \
RUN_JSON=/path/to/micro_sam/run_config.json \
INPUT_DIR=$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/keyence/patches/test \
DATASET_NAME=keyence \
INPUT_SCOPE=patches \
sbatch python/experiments/in_lab_shell/inference/benchmark_generalist_compute_template.sh
```

## Direct generalist CLI example

```bash
python python/experiments/benchmark_comp/compute_benchmark_runs.py \
  --strategy cellpose-sam \
  --run_json /path/to/run_config.json \
  --input_dir /path/to/patches_or_crop_by_cht/test \
  --output_dir /path/to/compute_benchmarks/cellpose_sam \
  --dataset_name chem_screen \
  --input_scope patches \
  --comparison both \
  --batch_sizes 1,2,4,8,16,32,64
```

## U-Net CHT inference time CLI example

Use `run_count --mode tail --benchmark_compute` to time CHT U-Net full-image segmentation only. The benchmark output row has `stage=cht_segmentation` and `input_scope=full_img`.

```bash
PYTHONPATH=python/zf_cht_cell_counter/src \
python -m zf_cht_cell_counter.cli.run_count \
  --img_dir /path/to/full_images \
  --inf_dir /path/to/unet_cht_benchmark \
  --img_type chem_screen \
  --mode tail \
  --batch_size 1 \
  --benchmark_compute \
  --benchmark_name unet_cht_latency_b1
```

For a supplementary U-Net CHT throughput run, repeat with larger `--batch_size` values (`1, 2, 4, 8, 16, 32, 64`) and compare the emitted CSV rows, stopping at OOM.

## HSPC preprocessing / CHT patching time CLI example

Use `run_count --mode full --benchmark_compute` to time the full deployed U-Net pipeline. The output table contains separate rows for:

- `stage=cht_segmentation`: CHT U-Net full-image inference.
- `stage=cht_crop_rotate_patch`: CHT crop, rotation, and patch extraction through `cht_patching.py`.
- `stage=hspc_segmentation`: HSPC U-Net patch segmentation and stitching/count output.

```bash
PYTHONPATH=python/zf_cht_cell_counter/src \
python -m zf_cht_cell_counter.cli.run_count \
  --img_dir /path/to/full_images \
  --inf_dir /path/to/unet_full_pipeline_benchmark \
  --img_type chem_screen \
  --mode full \
  --batch_size 1 \
  --benchmark_compute \
  --benchmark_name unet_full_pipeline_latency_b1
```

The HSPC preprocessing cost is the `cht_crop_rotate_patch` row in `unet_full_pipeline_latency_b1.csv` / `.json`.

## CSV-driven latency and OOM-sweep sbatches

The benchmark template can now read a CSV with this header:

```csv
STRATEGY,CONDA_ENV,RUN_JSON,INPUT_DIR,DATASET_NAME,INPUT_SCOPE
stardist,sdst_env,/path/to/stardist/run_config.json,$HOME/network/X/Labs/Blaser/share/shared_projects/AI_Manuscript_Images/shared_splits/chem_screen/crop_by_cht/test,chem_screen,cht
```

A concrete starter CSV is provided at `python/experiments/in_lab_shell/inference/generalist_compute_benchmark_example.csv`.

Run the main latency table (`batch_size=1`) for every row, skipping failed rows:

```bash
CSV_FILE=python/experiments/in_lab_shell/inference/generalist_compute_benchmark_example.csv \
sbatch python/experiments/in_lab_shell/inference/benchmark_generalist_latency_from_csv.sh
```

Run the supplementary OOM/throughput sweep for every row, skipping failed rows:

```bash
CSV_FILE=python/experiments/in_lab_shell/inference/generalist_compute_benchmark_example.csv \
sbatch python/experiments/in_lab_shell/inference/benchmark_generalist_oom_sweep_from_csv.sh
```

The shared template sets StarDist's `STARDIST_GPU_MEMORY_LIMIT_MB` to 80% of the detected GPU memory before invoking StarDist benchmarks. micro-SAM receives `--batch_sizes` through the benchmark driver; the micro-SAM run function records both requested batch size and effective per-image/tiled behavior.
