"""Compute benchmark runners for CHT preprocessing and HSPC model comparisons.

The functions in this module intentionally call the existing run functions for
U-Net, Cellpose-SAM, StarDist, and micro-SAM.  They do not reimplement model
inference; they only standardize batch-size sweeps, scope labels, and table
export.
"""
from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence, Any
import copy
import importlib.util
import sys

# Make the package src importable when this experiment module is executed from
# a model-specific conda environment.
_CURRENT_DIR = Path(__file__).resolve().parent
_SRC_PATH = _CURRENT_DIR.parent.parent / "zf_cht_cell_counter" / "src"
if str(_SRC_PATH) not in sys.path:
    sys.path.insert(0, str(_SRC_PATH))
    
from zf_cht_cell_counter.utils.measure_compute import (
    InferenceBenchmarkConfig,
    InferenceBenchmarkResult,
    benchmark_existing_segmentation_run,
    benchmark_inference_callable,
    write_benchmark_table,
)

def _load_function_from_file(
    module_name: str,
    file_path: Path,
    function_name: str,
    *,
    hide_experiments_package: Optional[str] = None,
) -> Callable[..., Any]:
    """Load a run function while avoiding experiment-package shadowing.

    Some benchmark targets have the same top-level package name as their
    installed dependency (for example ``python/experiments/micro_sam`` versus
    the conda-installed ``micro_sam`` package).  Loading those files while the
    experiments directory is on ``sys.path`` can make Python import the local
    experiment package instead of the conda package.
    """

    file_path = Path(file_path).resolve()
    experiments_dir = str(_CURRENT_DIR.parent.resolve())
    original_sys_path = list(sys.path)
    try:
        if hide_experiments_package is not None:
            sys.path[:] = [
                path for path in sys.path
                if str(Path(path or ".").resolve()) != experiments_dir
            ]
            loaded = sys.modules.get(hide_experiments_package)
            loaded_file = getattr(loaded, "__file__", None) if loaded is not None else None
            if loaded_file is not None and str(Path(loaded_file).resolve()).startswith(experiments_dir):
                del sys.modules[hide_experiments_package]

        file_parent = str(file_path.parent)
        if file_parent not in sys.path:
            sys.path.insert(0, file_parent)

        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load {module_name} from {file_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return getattr(module, function_name)
    finally:
        sys.path[:] = original_sys_path
        
RunFactory = Callable[[int], Callable[[], Any]]

@dataclass(frozen=True)
class DatasetBenchmarkSpec:
    """Input locations for one dataset/domain in the compute table."""

    name: str
    full_img_dir: Path
    cht_dir: Optional[Path] = None
    patches_dir: Optional[Path] = None


@dataclass(frozen=True)
class GeneralistModelSpec:
    """Run configuration for one generalist model."""

    strategy: str
    run_json: Path
    checkpoint: str = "best"


def normalize_batch_sizes(batch_sizes: Iterable[int]) -> list[int]:
    """Return sorted unique positive batch sizes."""

    values = sorted({int(bs) for bs in batch_sizes if int(bs) > 0})
    if not values:
        raise ValueError("At least one positive batch size is required.")
    return values


def count_model_inputs(input_dir: Path) -> int:
    """Count image-like inputs while excluding generated masks/labels/records."""

    input_dir = Path(input_dir).expanduser().resolve()
    image_suffixes = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".nd2", ".npy"}
    blocked_suffixes = (
        "_mask.png",
        "_seg.npy",
        "_inst.npy",
        "_probs.npy",
        "_weight.npy",
        "_flows.npy",
        "_croprot.png",
        "_full.png",
    )
    count = 0
    for path in sorted(input_dir.iterdir()) if input_dir.exists() else []:
        if not path.is_file():
            continue
        if path.suffix.lower() not in image_suffixes:
            continue
        if any(path.name.endswith(suffix) for suffix in blocked_suffixes):
            continue
        count += 1
    return count


def benchmark_batch_size_sweep(
    *,
    run_factory: RunFactory,
    strategy: str,
    stage: str,
    input_scope: str,
    input_dir: Path,
    batch_sizes: Iterable[int],
    output_csv: Path,
    output_json: Optional[Path] = None,
    benchmark_config: Optional[InferenceBenchmarkConfig] = None,
    notes: Optional[str] = None,
) -> list[InferenceBenchmarkResult]:
    """Benchmark an existing run function over a batch-size grid.

    ``run_factory`` receives the requested batch size and returns a zero-argument
    callable that performs exactly one production run for the selected model and
    input scope.
    """

    rows: list[InferenceBenchmarkResult] = []
    n_inputs = count_model_inputs(input_dir)
    for batch_size in normalize_batch_sizes(batch_sizes):
        row, _ = benchmark_existing_segmentation_run(
            run_fn=run_factory(batch_size),
            model_name=strategy,
            stage=stage,
            input_scope=input_scope,
            n_inputs=n_inputs,
            batch_size=int(batch_size),
            output_path=output_csv,
            config=benchmark_config,
            notes=notes,
        )
        rows.append(row)

    write_benchmark_table(rows, out_csv=output_csv, out_json=output_json)
    return rows


def cellpose_sam_run_factory(*, run_json: Path, input_dir: Path) -> RunFactory:
    """Create a batch-size-aware callable factory for Cellpose-SAM."""

    def _factory(batch_size: int) -> Callable[[], Any]:
        run_sam = _load_function_from_file(
            "cellpose_sam_run",
            _CURRENT_DIR.parent / "cellpose_sam" / "run_SAM.py",
            "run_SAM",
        )

        def _run() -> Any:
            return run_sam(
                run_json=Path(run_json).expanduser().resolve(),
                input_dir=Path(input_dir).expanduser().resolve(),
                batch_size=int(batch_size),
            )

        return _run

    return _factory


def stardist_run_factory(*, run_json: Path, input_dir: Path) -> RunFactory:
    """Create a callable factory for StarDist.

    The current StarDist inference function is per image/tiled; ``batch_size`` is
    accepted for table consistency and recorded as requested/effective metadata.
    """

    def _factory(batch_size: int) -> Callable[[], Any]:
        run_stardist_from_json = _load_function_from_file(
            "stardist_run",
            _CURRENT_DIR.parent / "stardist" / "run_stardist.py",
            "run_stardist_from_json",
        )

        def _run() -> Any:
            return run_stardist_from_json(
                run_json=Path(run_json).expanduser().resolve(),
                input_dir=Path(input_dir).expanduser().resolve(),
                batch_size=int(batch_size),
            )

        return _run

    return _factory


def microsam_run_factory(*, run_json: Path, input_dir: Path, checkpoint: str = "best") -> RunFactory:
    """Create a callable factory for micro-SAM automatic instance segmentation."""

    def _factory(batch_size: int) -> Callable[[], Any]:
        run_inference = _load_function_from_file(
            "microsam_run",
            _CURRENT_DIR.parent / "micro_sam" / "ms_run.py",
            "run_inference",
            hide_experiments_package="micro_sam"
        )
        
        def _run() -> Any:
            return run_inference(
                run_json=Path(run_json).expanduser().resolve(),
                input_dir=Path(input_dir).expanduser().resolve(),
                checkpoint=checkpoint,
                batch_size=int(batch_size),
            )

        return _run

    return _factory


def benchmark_generalist_on_dataset_scopes(
    *,
    dataset: DatasetBenchmarkSpec,
    model: GeneralistModelSpec,
    scopes: Sequence[str] = ("patches",),
    batch_sizes: Iterable[int] = (1,),
    output_dir: Path,
    benchmark_config: Optional[InferenceBenchmarkConfig] = None,
) -> list[InferenceBenchmarkResult]:
    """Run one generalist model over requested dataset/preprocessing scopes."""

    strategy = model.strategy.strip().lower().replace("_", "-")
    scope_dirs: Mapping[str, Optional[Path]] = {
        "full_img": dataset.full_img_dir,
        "cht": dataset.cht_dir,
        "patches": dataset.patches_dir,
    }
    factories = {
        "cellpose-sam": lambda input_dir: cellpose_sam_run_factory(run_json=model.run_json, input_dir=input_dir),
        "stardist": lambda input_dir: stardist_run_factory(run_json=model.run_json, input_dir=input_dir),
        "microsam": lambda input_dir: microsam_run_factory(run_json=model.run_json, input_dir=input_dir, checkpoint=model.checkpoint),
        "micro-sam": lambda input_dir: microsam_run_factory(run_json=model.run_json, input_dir=input_dir, checkpoint=model.checkpoint),
    }
    if strategy not in factories:
        raise ValueError(f"Unsupported generalist strategy: {model.strategy!r}")

    all_rows: list[InferenceBenchmarkResult] = []
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for scope in scopes:
        input_dir = scope_dirs.get(scope)
        if input_dir is None:
            continue
        input_dir = Path(input_dir).expanduser().resolve()
        csv_path = output_dir / f"{dataset.name}_{strategy}_{scope}_compute.csv"
        json_path = output_dir / f"{dataset.name}_{strategy}_{scope}_compute.json"
        rows = benchmark_batch_size_sweep(
            run_factory=factories[strategy](input_dir),
            strategy=strategy,
            stage="hspc_segmentation",
            input_scope=scope,
            input_dir=input_dir,
            batch_sizes=batch_sizes,
            output_csv=csv_path,
            output_json=json_path,
            benchmark_config=benchmark_config,
            notes=f"dataset={dataset.name}; existing generalist run function; scope={scope}",
        )
        all_rows.extend(rows)

    return all_rows


def benchmark_all_generalists(
    *,
    datasets: Sequence[DatasetBenchmarkSpec],
    models: Sequence[GeneralistModelSpec],
    scopes: Sequence[str],
    batch_sizes: Iterable[int],
    output_dir: Path,
    benchmark_config: Optional[InferenceBenchmarkConfig] = None,
) -> list[InferenceBenchmarkResult]:
    """Run every dataset x preprocessing scope x generalist model combination."""

    rows: list[InferenceBenchmarkResult] = []
    for dataset in datasets:
        for model in models:
            rows.extend(
                benchmark_generalist_on_dataset_scopes(
                    dataset=dataset,
                    model=model,
                    scopes=scopes,
                    batch_sizes=batch_sizes,
                    output_dir=output_dir,
                    benchmark_config=benchmark_config,
                )
            )
    combined_csv = Path(output_dir).expanduser().resolve() / "all_generalist_compute.csv"
    combined_json = Path(output_dir).expanduser().resolve() / "all_generalist_compute.json"
    write_benchmark_table(rows, out_csv=combined_csv, out_json=combined_json)
    return rows


def benchmark_cht_unet_batch_sizes(
    *,
    args: Namespace,
    inf_dir: Path,
    cfg: Any,
    rt: dict[str, Any],
    batch_sizes: Iterable[int],
    output_csv: Path,
    output_json: Optional[Path] = None,
    benchmark_config: Optional[InferenceBenchmarkConfig] = None,
) -> list[InferenceBenchmarkResult]:
    """Benchmark the production CHT U-Net function over batch sizes."""

    from zf_cht_cell_counter.pipelines.inference_pipeline import run_cht_inference_cfg

    input_dir = Path(inf_dir).expanduser().resolve()
    n_inputs = count_model_inputs(input_dir)
    rows: list[InferenceBenchmarkResult] = []
    for batch_size in normalize_batch_sizes(batch_sizes):
        run_args = copy.copy(args)
        run_args.batch_size = int(batch_size)
        row, _ = benchmark_inference_callable(
            run_fn=lambda run_args=run_args: run_cht_inference_cfg(args=run_args, inf_dir=input_dir, cfg=cfg, rt=rt),
            strategy="u-net",
            stage="cht_segmentation",
            input_scope="full_img",
            n_inputs=n_inputs,
            batch_size=int(batch_size),
            output_path=output_csv,
            config=benchmark_config,
            notes="Production CHT U-Net run over full images.",
        )
        rows.append(row)

    write_benchmark_table(rows, out_csv=output_csv, out_json=output_json)
    return rows


def benchmark_cht_patching_cost(
    *,
    args: Namespace,
    inf_dir: Path,
    cfg: Any,
    rt: dict[str, Any],
    output_csv: Path,
    output_json: Optional[Path] = None,
    benchmark_config: Optional[InferenceBenchmarkConfig] = None,
) -> tuple[InferenceBenchmarkResult, dict[str, Any]]:
    """Benchmark CHT crop/rotation/patch extraction from ``cht_patching.py``."""

    from zf_cht_cell_counter.config.runtime import build_patches_for_splits

    input_dir = Path(inf_dir).expanduser().resolve()
    n_inputs = count_model_inputs(input_dir)
    row, updated_rt = benchmark_inference_callable(
        run_fn=lambda: build_patches_for_splits(args=args, inf_dir=input_dir, cfg=cfg, rt=rt),
        strategy="shared",
        stage="cht_crop_rotate_patch",
        input_scope="cht",
        n_inputs=n_inputs,
        batch_size=None,
        output_path=output_csv,
        config=benchmark_config,
        notes="CHT crop, rotation, and patch extraction via dir_image_proc_cht.",
    )
    write_benchmark_table([row], out_csv=output_csv, out_json=output_json)
    return row, updated_rt


def is_out_of_memory_error(exc: BaseException) -> bool:
    """Return True for common PyTorch/CUDA/TensorFlow OOM exceptions."""

    message = str(exc).lower()
    return (
        "out of memory" in message
        or "resource exhausted" in message
        or "cudnn_status_alloc_failed" in message
        or "cuda error: out of memory" in message
    )


def write_instance_count_csv(*, input_dir: Path, out_csv: Path, suffix: str = "_inst.npy") -> Path:
    """Write a simple final-count CSV from existing instance-label outputs.

    This gives generalist model runs the same kind of final count artifact that
    the U-Net pipeline writes after segmentation/stitching.  Each non-zero label
    ID is counted as one cell/object for the file.
    """

    import csv
    import numpy as np

    input_dir = Path(input_dir).expanduser().resolve()
    out_csv = Path(out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for inst_path in sorted(input_dir.glob(f"*{suffix}")):
        labels = np.load(inst_path)
        unique_labels = np.unique(labels)
        count = int((unique_labels > 0).sum())
        rows.append({"file": inst_path.name, "stem": inst_path.name[: -len(suffix)], "count": count})

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "stem", "count"])
        writer.writeheader()
        writer.writerows(rows)
    return out_csv


def wrap_with_final_count_output(
    *,
    run_fn: Callable[[], Any],
    instance_dir: Path,
    count_csv: Path,
) -> Callable[[], Any]:
    """Return a callable that runs segmentation and writes the final count CSV."""

    def _run() -> dict[str, Any]:
        outputs = run_fn()
        count_path = write_instance_count_csv(input_dir=instance_dir, out_csv=count_csv)
        return {"segmentation_outputs": outputs, "count_csv": str(count_path)}

    return _run


def benchmark_main_latency_per_image(
    *,
    run_fn: Callable[[], Any],
    strategy: str,
    dataset_name: str,
    n_full_images: int,
    output_csv: Path,
    output_json: Optional[Path] = None,
    benchmark_config: Optional[InferenceBenchmarkConfig] = None,
    notes: Optional[str] = None,
) -> InferenceBenchmarkResult:
    """Measure the defensible main comparison: batch-size-1 full-pipeline latency.

    The supplied ``run_fn`` should include preprocessing, model inference,
    post-processing, and final segmentation/count writing.  The resulting
    ``ms_per_input`` is latency per original full image/embryo.
    """

    cfg = benchmark_config or InferenceBenchmarkConfig(warmup_runs=0, repeat_runs=1)
    row, _ = benchmark_inference_callable(
        run_fn=run_fn,
        strategy=strategy,
        stage="full_pipeline_latency",
        input_scope="full_pipeline",
        n_inputs=int(n_full_images),
        batch_size=1,
        output_path=output_csv,
        config=cfg,
        notes=f"main=batch_size_1_full_pipeline; dataset={dataset_name}; {notes or ''}".strip(),
    )
    write_benchmark_table([row], out_csv=output_csv, out_json=output_json)
    return row


def benchmark_supplementary_throughput_sweep(
    *,
    run_factory: RunFactory,
    strategy: str,
    dataset_name: str,
    input_dir: Path,
    output_csv: Path,
    output_json: Optional[Path] = None,
    batch_sizes: Iterable[int] = (1, 2, 4, 8, 16, 32, 64),
    stage: str = "hspc_segmentation",
    input_scope: str = "patches",
    benchmark_config: Optional[InferenceBenchmarkConfig] = None,
    stop_on_oom: bool = True,
    notes: Optional[str] = None,
) -> list[InferenceBenchmarkResult]:
    """Run the supplementary practical throughput sweep and stop at OOM.

    This answers: if hundreds of embryos are processed on the same GPU, which
    method finishes fastest and what peak VRAM does that fastest stable run use?
    """

    rows: list[InferenceBenchmarkResult] = []
    n_inputs = count_model_inputs(input_dir)
    cfg = benchmark_config or InferenceBenchmarkConfig(warmup_runs=0, repeat_runs=1)
    for batch_size in normalize_batch_sizes(batch_sizes):
        try:
            row, _ = benchmark_existing_segmentation_run(
                run_fn=run_factory(batch_size),
                model_name=strategy,
                stage=stage,
                input_scope=input_scope,
                n_inputs=n_inputs,
                batch_size=int(batch_size),
                output_path=output_csv,
                config=cfg,
                notes=f"supplementary=throughput_sweep; dataset={dataset_name}; {notes or ''}".strip(),
            )
        except RuntimeError as exc:
            if stop_on_oom and is_out_of_memory_error(exc):
                break
            raise
        rows.append(row)

    write_benchmark_table(rows, out_csv=output_csv, out_json=output_json)
    return rows


def select_fastest_stable_row(rows: Sequence[InferenceBenchmarkResult]) -> Optional[InferenceBenchmarkResult]:
    """Select the stable sweep row with maximum throughput, falling back to min time."""

    if not rows:
        return None
    return max(
        rows,
        key=lambda row: (
            row.throughput_inputs_per_s if row.throughput_inputs_per_s is not None else -1.0,
            -row.wall_time_mean_s,
        ),
    )


def write_fastest_stable_summary(
    *,
    rows: Sequence[InferenceBenchmarkResult],
    out_csv: Path,
    out_json: Optional[Path] = None,
) -> Optional[InferenceBenchmarkResult]:
    """Write a one-row summary for the fastest non-OOM throughput setting."""

    fastest = select_fastest_stable_row(rows)
    if fastest is None:
        return None
    write_benchmark_table([fastest], out_csv=out_csv, out_json=out_json)
    return fastest


def run_generalist_main_and_supplementary(
    *,
    dataset: DatasetBenchmarkSpec,
    model: GeneralistModelSpec,
    output_dir: Path,
    full_pipeline_run_factory: RunFactory,
    n_full_images: Optional[int] = None,
    throughput_input_dir: Optional[Path] = None,
    batch_sizes: Iterable[int] = (1, 2, 4, 8, 16, 32, 64),
    benchmark_config: Optional[InferenceBenchmarkConfig] = None,
) -> dict[str, Any]:
    """Run both requested comparisons for one generalist method.

    Main comparison uses batch size 1 and expects ``full_pipeline_run_factory(1)``
    to include preprocessing, segmentation, post-processing, and final count
    writing. Supplementary comparison sweeps batch sizes on the selected model
    input directory, typically the generated patch directory.
    """

    strategy = model.strategy.strip().lower().replace("_", "-")
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if n_full_images is None:
        n_full_images = count_model_inputs(dataset.full_img_dir)
    main_csv = output_dir / f"{dataset.name}_{strategy}_main_latency_b1.csv"
    main_json = output_dir / f"{dataset.name}_{strategy}_main_latency_b1.json"
    main_row = benchmark_main_latency_per_image(
        run_fn=full_pipeline_run_factory(1),
        strategy=strategy,
        dataset_name=dataset.name,
        n_full_images=int(n_full_images),
        output_csv=main_csv,
        output_json=main_json,
        benchmark_config=benchmark_config,
    )

    sweep_rows: list[InferenceBenchmarkResult] = []
    fastest = None
    if throughput_input_dir is not None:
        sweep_csv = output_dir / f"{dataset.name}_{strategy}_throughput_sweep.csv"
        sweep_json = output_dir / f"{dataset.name}_{strategy}_throughput_sweep.json"
        sweep_rows = benchmark_supplementary_throughput_sweep(
            run_factory=full_pipeline_run_factory,
            strategy=strategy,
            dataset_name=dataset.name,
            input_dir=Path(throughput_input_dir),
            output_csv=sweep_csv,
            output_json=sweep_json,
            batch_sizes=batch_sizes,
            benchmark_config=benchmark_config,
        )
        fastest = write_fastest_stable_summary(
            rows=sweep_rows,
            out_csv=output_dir / f"{dataset.name}_{strategy}_fastest_stable.csv",
            out_json=output_dir / f"{dataset.name}_{strategy}_fastest_stable.json",
        )

    return {"main_latency": main_row, "throughput_sweep": sweep_rows, "fastest_stable": fastest}


def parse_batch_sizes_arg(value: str) -> list[int]:
    """Parse comma-separated batch sizes such as ``1,2,4,8,16,32,64``."""

    return normalize_batch_sizes(int(part.strip()) for part in value.split(",") if part.strip())


def generalist_factory_for_strategy(
    *,
    strategy: str,
    run_json: Path,
    input_dir: Path,
    checkpoint: str = "best",
) -> RunFactory:
    """Return the existing-run-function factory for a generalist strategy."""

    normalized = strategy.strip().lower().replace("_", "-")
    if normalized == "cellpose-sam":
        return cellpose_sam_run_factory(run_json=run_json, input_dir=input_dir)
    if normalized == "stardist":
        return stardist_run_factory(run_json=run_json, input_dir=input_dir)
    if normalized in {"microsam", "micro-sam"}:
        return microsam_run_factory(run_json=run_json, input_dir=input_dir, checkpoint=checkpoint)
    raise ValueError(f"Unsupported strategy: {strategy!r}")


def run_generalist_benchmark_cli(args: Any) -> dict[str, Any]:
    """CLI implementation for main latency and/or throughput comparisons."""

    strategy = str(args.strategy).strip().lower().replace("_", "-")
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_json = Path(args.run_json).expanduser().resolve()
    dataset_name = str(args.dataset_name)
    input_scope = str(args.input_scope)
    batch_sizes = parse_batch_sizes_arg(str(args.batch_sizes))
    bench_cfg = InferenceBenchmarkConfig(
        warmup_runs=int(args.warmup_runs),
        repeat_runs=int(args.repeat_runs),
        synchronize_cuda=not bool(args.no_cuda_sync),
    )
    factory = generalist_factory_for_strategy(
        strategy=strategy,
        run_json=run_json,
        input_dir=input_dir,
        checkpoint=str(args.checkpoint),
    )

    results: dict[str, Any] = {}
    if args.comparison in {"main", "both"}:
        count_csv = output_dir / f"{dataset_name}_{strategy}_{input_scope}_main_counts.csv"
        main_run = wrap_with_final_count_output(
            run_fn=factory(1),
            instance_dir=input_dir,
            count_csv=count_csv,
        )
        n_images = int(args.n_full_images) if args.n_full_images is not None else count_model_inputs(input_dir)
        results["main"] = benchmark_main_latency_per_image(
            run_fn=main_run,
            strategy=strategy,
            dataset_name=dataset_name,
            n_full_images=n_images,
            output_csv=output_dir / f"{dataset_name}_{strategy}_{input_scope}_main_latency_b1.csv",
            output_json=output_dir / f"{dataset_name}_{strategy}_{input_scope}_main_latency_b1.json",
            benchmark_config=bench_cfg,
            notes=f"input_scope={input_scope}; includes final *_inst.npy count CSV writing",
        )

    if args.comparison in {"throughput", "both"}:
        sweep_rows = benchmark_supplementary_throughput_sweep(
            run_factory=factory,
            strategy=strategy,
            dataset_name=dataset_name,
            input_dir=input_dir,
            output_csv=output_dir / f"{dataset_name}_{strategy}_{input_scope}_throughput_sweep.csv",
            output_json=output_dir / f"{dataset_name}_{strategy}_{input_scope}_throughput_sweep.json",
            batch_sizes=batch_sizes,
            stage="hspc_segmentation",
            input_scope=input_scope,
            benchmark_config=bench_cfg,
            stop_on_oom=not bool(args.no_stop_on_oom),
        )
        results["throughput"] = sweep_rows
        results["fastest_stable"] = write_fastest_stable_summary(
            rows=sweep_rows,
            out_csv=output_dir / f"{dataset_name}_{strategy}_{input_scope}_fastest_stable.csv",
            out_json=output_dir / f"{dataset_name}_{strategy}_{input_scope}_fastest_stable.json",
        )

    return results


def build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run generalist compute benchmarks: main batch-size-1 latency and/or throughput sweep."
    )
    parser.add_argument("--strategy", required=True, choices=["cellpose-sam", "stardist", "microsam", "micro-sam"])
    parser.add_argument("--run_json", required=True, help="Run config JSON for the selected model.")
    parser.add_argument("--input_dir", required=True, help="Directory for this preprocessing scope: full_img, cht, or patches.")
    parser.add_argument("--output_dir", required=True, help="Where benchmark CSV/JSON outputs should be written.")
    parser.add_argument("--dataset_name", required=True, help="Dataset/domain label, e.g. keyence or chem_screen.")
    parser.add_argument("--input_scope", default="patches", choices=["full_img", "cht", "patches", "full_pipeline"])
    parser.add_argument("--comparison", default="both", choices=["main", "throughput", "both"])
    parser.add_argument("--batch_sizes", default="1,2,4,8,16,32,64,128")
    parser.add_argument("--checkpoint", default="best", help="micro-SAM checkpoint selector; ignored by other strategies.")
    parser.add_argument("--n_full_images", type=int, default=None, help="Original image count for main latency; defaults to input count.")
    parser.add_argument("--warmup_runs", type=int, default=0)
    parser.add_argument("--repeat_runs", type=int, default=1)
    parser.add_argument("--no_cuda_sync", action="store_true")
    parser.add_argument("--no_stop_on_oom", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_generalist_benchmark_cli(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
