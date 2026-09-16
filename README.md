# zf_cht_cell_counter_project

Research workflows used to develop and evaluate computer-vision methods for segmenting the caudal hematopoietic tissue (CHT) and counting fluorescent cells in zebrafish images.

This repository contains experiment scripts, model-comparison workflows, preprocessing utilities, evaluation code, scheduler wrappers, and manuscript analysis. It is **not** the user-facing cell-counting package. The maintained tool and its command documentation live in the separate [`zf_cht_cell_counter`](https://github.com/x-vesco/zf_cht_cell_counter) repository. Several workflows here import that package.

------------------------------------------------------------------------

## Repository map

| Path | Contents |
|---|---|
| [`python/experiments/`](python/experiments/) | Python research workflows, organized by experiment family and described in detail below. |
| [`R/`](R/) | R analysis, plotting, metric summarization, and helper scripts. Many scripts expect local data paths. |
| [`Rmd/`](Rmd/) | R Markdown reports, manuscript figures, posters, and historical lab-meeting notebooks. |
| [`envs/`](envs/) | Reconstructed Conda environment definitions for the four observed Python environments. These are practical drafts, not exact exports. |
| [`md/`](md/) | Additional project notes about configurations, ROI files, and compute-benchmark submissions. |
| [`library_catalogs/`](library_catalogs/) | Historical R library catalog snapshots from the research systems. |

## `python/experiments/` structure

The experiment tree is a collection of research programs rather than one
installable Python package. Some files are direct command-line entry points,
some provide functions imported by nearby scripts, and others are configured
analyses with paths or parameters set in the file. Inspect a file for an
`if __name__ == "__main__"` block and an argument parser before treating it as
a direct command-line program.

### `analysis/`

Postprocessing and exploratory comparisons of experiment outputs:

* combines patch-level instance segmentations into image-level results;
* creates maximum-intensity projections and reorganizes annotated images;
* characterizes datasets and compares normalization, loss, full-image, and
  instance-segmentation results; and
* contains older scratch analyses, including a few files whose existing syntax
  errors are retained as historical research material.

Most own-model analyses require `zf_cht_cell_counter_test`. Files that compare
Cellpose results also need the `tail_label` environment and the external counter
package.

### `benchmark_comp/`

Generalist-model dataset and compute benchmarking:

* `a01_install_comp_ds.py` obtains benchmark datasets through `torch-em`;
* `a02_dataset_metrics_calc.py` calculates dataset characteristics;
* `a03_clip_embed_comp.py` and `image_simularity_transformer.py` calculate CLIP
  embeddings/similarity summaries;
* `compute_benchmark_runs.py` measures inference runtime, throughput, memory,
  and out-of-memory behavior from model run JSON files;
* `iter_geom_config.py` and `multi_annot_script.py` prepare geometry and
  multi-annotator inputs; and
* `benchmark_utils.py` supplies shared data loading, resizing, metadata, and
  evaluation helpers used by multiple model families.

The model selected by a benchmark determines the environment: `tail_label` for
Cellpose-SAM, `micro-sam_env` for micro-sam, and `sdst_env` for StarDist.

### `cellpose_sam/`

Cellpose-SAM training, inference, and parameter-sweep experiments.
`SAM_by_epoch.py`, `run_SAM.py`, and `sweep_cpsam_inference.py` are the current
command-line entry points. `cellpose_utils.py` is shared support code; the other
files preserve additional epoch, full-image, HSPC, parameter, continuation, and
result-assembly experiments. Use `tail_label` and install the external counter
for shared preprocessing and evaluation functions.

### `micro_sam/`

micro-sam training and inference experiments:

* `ms_train.py` trains/evaluates a micro-sam model;
* `ms_run.py` runs inference from a saved run configuration;
* `sweep_ms_inference.py` explores automatic mask-generation settings;
* `debug_ms_load.py` checks dataset/model loading; and
* `ms_utils.py` contains shared configuration and inference helpers.

Files prefixed with `outdated_` are retained legacy workflows and reference
modules that are no longer present. Use `micro-sam_env` for this directory.

### `stardist/`

StarDist comparison workflows. The directory contains standard, lazy-loading,
and hybrid training variants; run-configuration inference; inference parameter
sweeps; and result assembly. Use `sdst_env`. Several scripts also import metric
or preprocessing helpers from the external counter package.

### `training/`

Own-model experiment preparation and training around `zf_cht_cell_counter`:

* builds shared train/test/validation splits and run JSON files;
* prepares cropped CHT data and generalist-comparison inputs;
* runs CHT/HSPC training experiments;
* constructs treatment-exclusion and drug-curve inputs;
* benchmarks weight-map implementations; and
* recreates validation inputs and instance-agreement analyses.

The nested [`training/configs/`](python/experiments/training/configs/) JSON files
describe CHT and HSPC experiments for chemical-screen, Keyence, combined, and
loss/augmentation sweeps. They are configuration inputs, not executable files.
Use `zf_cht_cell_counter_test` and install the external counter.

### `interhuman/`

Prepares annotations for comparison, postprocesses model results, and calculates
agreement between annotators. The `interhuman_bash/` wrappers preserve model-
specific Cellpose-SAM, micro-sam, and StarDist command sequences. These wrappers
do not consistently activate environments themselves; use the environment for
the model being evaluated plus the external counter package.

### `in_lab_shell/`

Shell and Slurm orchestration used on the research compute systems. These files
are reproducibility records and starting templates, **not portable turnkey
jobs**. Most set Slurm CPU, memory, time, and GPU requirements; many embed lab
storage paths, checkpoint locations, CUDA device choices, or dataset-specific
environment variables. Review the complete command, replace paths, and confirm
the requested accelerator before submitting anything.

#### Generalist orchestration

| Scripts | What they do | Environment behavior |
|---|---|---|
| `generalist_sweep.sh`, `test_generalist_sweep.sh` | Run matched Cellpose-SAM, micro-sam, and StarDist training comparisons across percentages, scales, image scopes, and datasets. | Dispatch to `tail_label`, `micro-sam_env`, and `sdst_env`, respectively. |
| `ms_cpsam_gen_sweep.sh` | Run the paired micro-sam and Cellpose-SAM subset of the generalist comparison. | Switches between `micro-sam_env` and `tail_label`. |
| `stardist_only_generalist_sweep.sh` | Run the StarDist-only hybrid-training sweep. | Uses `sdst_env`. |
| `all_model.sh` | Launch several dataset/scope combinations through the generalist sweep driver. | Multi-environment wrapper. |
| `quick_comb_val.sh` | Iterate over saved combined-model JSON files and run validation inference. | Assumes the caller already selected the own-model environment. |
| `example_clis.sh` | A command notebook containing example training, inference, and assembly invocations. | Explicitly switches among comparison environments; do not execute the whole file blindly. |

The generalist drivers call `cellpose_sam/SAM_by_epoch.py`,
`micro_sam/ms_train.py`, and `stardist/train_stardist.py` (or the hybrid
StarDist trainer). Their environment variables control items such as dataset
root, split type (`cht`, full image, or patches), percentage/scale, starting
model, epoch limits, geometry configuration, and whether CHT cropping is used.

#### `cht/`: CHT and full-image comparisons

* `all_cp.sh`, `all_ms.sh`, and `all_sd.sh` submit Cellpose-SAM, micro-sam, and
  StarDist CHT comparisons across multiple datasets.
* `sd_cbd.sh` and `sd_cs.sh` submit focused StarDist runs for the combined and
  chemical-screen datasets.

These wrappers configure `IMG_TYPE`, `SPLIT_TYPE=cht`, percentage/diameter, CHT
cropping, and dataset/output paths, then delegate to a generalist sweep driver.
The model prefix identifies the environment: `cp` uses `tail_label`, `ms` uses
`micro-sam_env`, and `sd` uses `sdst_env`.

#### `full_img/`: full-image model comparisons

| Model family | Scripts | Purpose |
|---|---|---|
| Cellpose-SAM | `cpsam_50_cmd.sh`, `cpsam_50_key.sh`, `cpsam_ns_cbd.sh`, `cpsam_ns_cs.sh`, `cpsam_ns_key.sh`, `cpsam_t_cbd.sh`, `cpsam_t_cs.sh` | Fixed-percentage, no-scaling, and trained-model runs on combined, chemical-screen, and Keyence full images. |
| micro-sam | `all_ms.sh`, `ms_50_key.sh`, `ms_ns_cbd.sh`, `ms_ns_cs.sh`, `ms_ns_key.sh` | Aggregate, fixed-percentage, and no-scaling full-image runs. |
| StarDist | `ds_stardist_75.sh`, `sd_50_cs.sh`, `sd_ns_cbd.sh`, `sd_ns_cs.sh`, `sd_ns_key.sh` | Dataset-scale/percentage and no-scaling full-image runs. |

These scripts primarily set experiment variables and call the generalist driver;
use `tail_label`, `micro-sam_env`, or `sdst_env` according to the model family.
Suffixes are experiment shorthand: `key` is Keyence, `cs` is chemical screen,
`cbd` is combined, `ns` is no scaling, and `t` denotes the trained-model branch
used by those wrappers.

#### `patchwise/`: patch-level comparisons

| Model family | Scripts | Purpose |
|---|---|---|
| Aggregate | `all_cbd.sh`, `all_ms_crop_by_cht.sh` | Combined-data sweeps and micro-sam runs using CHT-derived crops. |
| Cellpose-SAM | `cp_8x_cs.sh`, `cp_8x_key.sh`, `cpsam_50_key.sh` | Eight-times scale or fixed-percentage patch comparisons. |
| micro-sam | `ms_8x_cs.sh`, `ms_8x_key.sh` | Eight-times scale patch comparisons. |
| StarDist | `sd_4x_key_ph.sh`, `sd_50_75_cbd_ph.sh`, `sd_75_100_key_ph.sh`, `sd_75_cbd_ph.sh`, `sd_75_cs_ph.sh` | Scale/percentage patch sweeps, with patch-height/eager-loading settings. |

These set `SPLIT_TYPE=patches` and then use the same model-to-environment mapping
as the generalist scripts.

#### `inference/`: inference sweeps and compute benchmarks

| Scripts | Role | Environment |
|---|---|---|
| `cpsam_inf.sh`, `cs_cpsam_inf.sh`, `val_cpsam_inf.sh` | Cellpose-SAM test/chemical-screen/validation parameter sweeps via `sweep_cpsam_inference.py`. | `tail_label` |
| `ms_inf.sh`, `ms_cs_inf.sh`, `val_ms_inf.sh` | micro-sam inference sweeps via `sweep_ms_inference.py`. | `micro-sam_env` |
| `stardist_inf.sh`, `cs_sd_inf.sh`, `sing_cs_sd_inf.sh`, `val_sd_inf.sh` | StarDist inference sweeps via `sweep_inference_stardist.py`. | `sdst_env` |
| `benchmark_generalist_compute_template.sh` | Common Slurm driver for runtime, throughput, memory, batch-size, and OOM measurement via `compute_benchmark_runs.py`. | Validates a strategy-specific environment. |
| `benchmark_generalist_latency_from_csv.sh`, `benchmark_generalist_oom_sweep_from_csv.sh` | Configure the common benchmark template for latency or ascending-batch/OOM CSV manifests. | Each CSV row supplies the model strategy and environment. |

The benchmark CSV schema is documented in
[`md/compute_benchmark_sbatch_examples.md`](md/compute_benchmark_sbatch_examples.md).
Inference wrappers include concrete lab paths and worker/GPU settings that must
be changed for another system.

#### `own_methods/`: counter training, validation, and performance work

All scripts in this directory target the separately maintained counter and
normally use `zf_cht_cell_counter_test`.

| Scripts | Major purpose |
|---|---|
| `TEST_aug_lr_rgb_cht.sh`, `TEST_combined_hspc.sh`, `TEST_hspc.sh` | Small/debug training sweeps for augmentation, learning-rate, RGB, weight-map, and HSPC settings. |
| `all_aug.sh`, `alt_weight_hspc.sh`, `aug_lr_rgb_cht.sh`, `aug_lr_rgb_hspc.sh`, `trainfxn_hspc.sh` | Augmentation, alternative weighting, color/learning-rate, and loss-function comparisons through `zf_cht_cell_counter.cli.sweep_train_splits`. |
| `cht_train_compute_retrain.sh`, `cutoff_sweep.sh`, `model_arch_swp.sh` | CHT retraining/compute measurement, size-cutoff routing, and architecture sweeps. |
| `iter_cbd.sh`, `iter_cs.sh` | Iterate over combined and chemical-screen training specification files. |
| `gpu0_treat_swp.sh`, `gpu1_treat_swp.sh`, `treatment_run_val.sh` | Split treatment-exclusion training across GPUs and validate treatment runs. |
| `gfp_runx1.sh`, `gfp_runx1_val.sh`, `run_annika_green.sh` | GFP/Runx1 or collaborator-specific training and validation jobs. |
| `uw.sh`, `uw_oob_inf.sh`, `uw_val_1.sh`, `uw_val_2.sh`, `uw_val_3.sh`, `uw_val_4.sh` | Unweighted-model training, out-of-bounds inference, and partitioned validation runs. |
| `ib_val.sh`, `run_full_val.sh` | Saved-model/full validation pipelines. |
| `inst_seg_rescale.sh` | Run the chemical-screen and Keyence instance-segmentation analyses at configured scales. |
| `benchmark_cht_preproc_modes.sh` | Compare CHT preprocessing backends without launching a full training sweep. |
| `full_own_latency_sweep.sh`, `own_latency_sweep_cv2_roi.sh`, `upd_own_latency_sweep.sh` | Measure end-to-end counter inference latency with different preprocessing paths/configurations. |
| `unet_run_count_batch_size_probe.sh` | Probe CHT and HSPC U-Net batch sizes while avoiding repeated preprocessing. |

Most training wrappers call `zf_cht_cell_counter.cli.sweep_train_splits`; most
validation and latency wrappers call `zf_cht_cell_counter.cli.run_count`. Their
JSON paths refer to files under `training/configs/` or to generated experiment
artifacts. Several scripts set `PYTHONPATH` to the historical submodule location;
an editable installation of the external counter is preferable.

### `debugging/`

Small diagnostics for augmentation jitter, treatment exclusion, and run-JSON
construction. They are manually configured research utilities, primarily for
`zf_cht_cell_counter_test`.

### `viz/`

Visualization and output-reconstruction utilities: ground-truth instance
panels, stitched validation images, SVG CHT outlines, ND2 previews, weight-map
figures, and image-wise result panels. Most depend on the external counter and
use `zf_cht_cell_counter_test`.

### `other_lab_organoid/`

A separate 3-D ND2 organoid Cellpose-SAM inference workflow and its Slurm
wrapper. The wrapper explicitly uses `tail_label`. It is seperate work, 
not part of the primary zebrafish counting pipeline.


## Environments

Four environment reconstructions are provided:

| Environment | Main use |
|---|---|
| [`zf_cht_cell_counter_test`](envs/zf_cht_cell_counter_test.yml) | Own-model preprocessing, training, inference, evaluation, and visualization. |
| [`tail_label`](envs/tail_label.yml) | Cellpose-SAM and organoid comparison workflows. |
| [`micro-sam_env`](envs/micro-sam_env.yml) | microSAM raining, inference, and comparisons. and related benchmark dataset utilities. |
| [`sdst_env`](envs/sdst_env.yml) | StarDist training, inference, and comparisons. |

Create an environment from the repository root, for example:

```bash
conda env create -f envs/micro-sam_env.yml
conda activate micro-sam_env
```

## External counter dependency

```bash
git clone https://github.com/x-vesco/zf_cht_cell_counter.git ../zf_cht_cell_counter
conda activate zf_cht_cell_counter_test
python -m pip install -e where/this/conda_env/saves/zf_cht_cell_counter
```

## Working with the research scripts

Use this quick reference to locate the relevant workflow family:

| Workflow family | Location | Primary environment |
|---|---|---|
| Postprocessing and exploratory comparisons | [`analysis/`](python/experiments/analysis/) | `zf_cht_cell_counter_test`; Cellpose comparisons also use `tail_label` |
| Generalist datasets and compute benchmarks | [`benchmark_comp/`](python/experiments/benchmark_comp/) | Model-dependent: `tail_label`, `micro-sam_env`, or `sdst_env` |
| Cellpose-SAM training and inference | [`cellpose_sam/`](python/experiments/cellpose_sam/) | `tail_label` |
| micro-sam training and inference | [`micro_sam/`](python/experiments/micro_sam/) | `micro-sam_env` |
| StarDist training and inference | [`stardist/`](python/experiments/stardist/) | `sdst_env` |
| Own-model data preparation and training | [`training/`](python/experiments/training/) | `zf_cht_cell_counter_test` |
| Inter-annotator agreement | [`interhuman/`](python/experiments/interhuman/) | Model-dependent plus the external counter |
| Shell and Slurm orchestration | [`in_lab_shell/`](python/experiments/in_lab_shell/) | Model-dependent; each group is described above |
| Diagnostics | [`debugging/`](python/experiments/debugging/) | Primarily `zf_cht_cell_counter_test` |
| Visualization and reconstruction | [`viz/`](python/experiments/viz/) | Primarily `zf_cht_cell_counter_test` |
| 3-D organoid comparison | [`other_lab_organoid/`](python/experiments/other_lab_organoid/) | `tail_label` |

Then follow these steps:

1. Select the workflow family from the quick-reference table and read its
   detailed subsection under [`python/experiments/` structure](#pythonexperiments-structure).
2. Determine whether the file is a direct CLI, a supporting module, or a
   configured top-level analysis by inspecting its main guard and parser.
3. Create and activate the corresponding environment, then install the external
   counter when the script imports it.
4. Inspect the script and any calling shell wrapper for dataset paths, model
   checkpoints, run JSON files, environment variables, and scheduler assumptions.
5. Start with `--help` where supported. Do not launch training, a dataset
   download, or full inference merely as a smoke test.

## R analyses and reports

The R and R Markdown material was not used in any aspects of the final
manuscript but instead encapsulates intermediate metrics,  report
figures, and exploratory analyses. Common packages include `tidyverse`,
`cowplot`, `patchwork`, `reticulate`, `knitr`, `here`, `ggtext`, `ggpubr`,
`RColorBrewer`, `pheatmap`, `Rtsne`, `ComplexHeatmap`, `circlize`, and `gt`.
Many files use machine-specific paths or source other local scripts. 
