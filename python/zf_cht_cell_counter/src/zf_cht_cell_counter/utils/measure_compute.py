### CODE IS WRITTEN BY CODEX -- Xavier read it and reviewed with docs
from __future__ import annotations

import csv
import json
import os
import sys
import platform
import subprocess
import time
from datetime import datetime
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional, Tuple, Union
import torch
import socket 
import psutil

## for TRAINING --------

@dataclass
class EpochMetric:
    epoch: int
    epoch_span: int
    epoch_seconds: float
    epoch_seconds_per_logical_epoch: float
    mean_step_seconds: float
    max_step_seconds: float
    samples_seen: int
    throughput_samples_per_sec: float
    cpu_ram_peak_gb: float
    gpu_vram_peak_gb: Optional[float]
    gpu_query_note: Optional[str]
    
class TrainingMetricsTracker:
    """Lightweight tracker for wall-clock, throughput, RAM, and GPU memory metrics."""

    def __init__(
        self,
        output_dir: str | Path,
        run_name: str,
        patch_size: Optional[str] = None,
        upscale_factor: Optional[float] = None,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.patch_size = patch_size
        self.upscale_factor = upscale_factor

        self.run_start = time.perf_counter()
        self.run_end: Optional[float] = None

        self.current_epoch = 0
        self.current_epoch_span = 1
        self.epoch_start: Optional[float] = None
        self.epoch_step_times: list[float] = []
        self.epoch_samples_seen = 0

        self.global_step = 0
        self.steps_to_best: Optional[int] = None
        self.epoch_of_best: Optional[int] = None
        self.seconds_to_best: Optional[float] = None
        self.best_metric_value: Optional[float] = None

        self.cpu_ram_peak_bytes = 0
        self.gpu_vram_peak_bytes = 0
        self.gpu_query_note: Optional[str] = None
        
        self.epoch_metrics: list[EpochMetric] = []

    def _current_cpu_ram(self) -> int:
        rss = _cpu_peak_bytes()
        self.cpu_ram_peak_bytes = max(self.cpu_ram_peak_bytes, rss)
        return rss

    def _query_gpu(self) -> Tuple[Optional[str], Optional[int]]:
        self.gpu_query_note = None
        disable_nvml = os.getenv("ZF_DISABLE_NVML", "").strip().lower() in {"1", "true", "yes", "y"}
        if disable_nvml:
            self.gpu_query_note = "disabled_by_env"
            return None, None
        ## try to get pid speciifc run 
        pid = os.getpid()
    
        name_cmd = [
            "nvidia-smi",
            "--query-gpu=name",
            "--format=csv,noheader",
        ]
        proc_name = subprocess.run(name_cmd, check=False, capture_output=True, text=True)
        gpu_name = None
        if proc_name.returncode == 0:
            lines = [x.strip() for x in proc_name.stdout.strip().splitlines() if x.strip()]
            if lines:
                gpu_name = lines[0]
    
        mem_cmd = [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ]
        proc_mem = subprocess.run(mem_cmd, check=False, capture_output=True, text=True)
    
        if proc_mem.returncode == 0:
            total_mib = 0
            found = False
    
            for line in proc_mem.stdout.strip().splitlines():
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) != 2:
                    continue
    
                try:
                    row_pid = int(parts[0])
                    used_mib = int(parts[1])
                except ValueError:
                    continue
    
                if row_pid == pid:
                    total_mib += used_mib
                    found = True
    
            if found:
                mem_used_bytes = total_mib * 1024 * 1024
                self.gpu_vram_peak_bytes = max(self.gpu_vram_peak_bytes, mem_used_bytes)
                self.gpu_query_note = "pid_specific"
                return gpu_name, mem_used_bytes
    
        # -------------------------
        # Fallback: total memory used on first listed GPU
        # -------------------------
        fallback_cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.used",
            "--format=csv,noheader,nounits",
        ]
        proc = subprocess.run(fallback_cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0:
            self.gpu_query_note = "unavailable"
            return gpu_name, None
    
        lines = [x.strip() for x in proc.stdout.strip().splitlines() if x.strip()]
        if not lines:
            self.gpu_query_note = "unavailable"
            return gpu_name, None
    
        first_line = lines[0]
        try:
            fallback_gpu_name, mem_used_mib = [p.strip() for p in first_line.split(",", maxsplit=1)]
            mem_used_bytes = int(mem_used_mib) * 1024 * 1024
        except (ValueError, IndexError):
            self.gpu_query_note = "unavailable"
            return gpu_name, None
    
        self.gpu_vram_peak_bytes = max(self.gpu_vram_peak_bytes, mem_used_bytes)
        self.gpu_query_note = "fallback_total_gpu"
        return fallback_gpu_name, mem_used_bytes
      
    def start_epoch(self, epoch: int, epoch_span: int = 1) -> None:
        self.current_epoch = epoch
        self.current_epoch_span = max(int(epoch_span), 1)
        self.epoch_start = time.perf_counter()
        self.epoch_step_times = []
        self.epoch_samples_seen = 0

    def record_step(self, step_start: float, samples_in_batch: int) -> None:
        duration = time.perf_counter() - step_start
        self.epoch_step_times.append(duration)
        self.epoch_samples_seen += int(samples_in_batch)
        self.global_step += 1

        self._current_cpu_ram()
        self._query_gpu()

    def end_epoch(self) -> EpochMetric:
        if self.epoch_start is None:
            raise RuntimeError("start_epoch must be called before end_epoch.")

        epoch_seconds = time.perf_counter() - self.epoch_start
        epoch_seconds_per_logical_epoch = epoch_seconds / float(self.current_epoch_span)
        mean_step = sum(self.epoch_step_times) / max(1, len(self.epoch_step_times))
        max_step = max(self.epoch_step_times) if self.epoch_step_times else 0.0
        throughput = self.epoch_samples_seen / max(epoch_seconds, 1e-8)

        epoch_metric = EpochMetric(
            epoch=self.current_epoch,
            epoch_span=self.current_epoch_span,
            epoch_seconds=epoch_seconds,
            epoch_seconds_per_logical_epoch=epoch_seconds_per_logical_epoch,
            mean_step_seconds=mean_step,
            max_step_seconds=max_step,
            samples_seen=self.epoch_samples_seen,
            throughput_samples_per_sec=throughput,
            cpu_ram_peak_gb=self.cpu_ram_peak_bytes / (1024**3),
            gpu_vram_peak_gb=(self.gpu_vram_peak_bytes / (1024**3)) if self.gpu_vram_peak_bytes > 0 else None,
            gpu_query_note=self.gpu_query_note,
        )
        self.epoch_metrics.append(epoch_metric)
        return epoch_metric

    def maybe_mark_best(self, monitored_metric_value: float, maximize: bool = True) -> bool:
        is_better = False
        if self.best_metric_value is None:
            is_better = True
        elif maximize and monitored_metric_value > self.best_metric_value:
            is_better = True
        elif (not maximize) and monitored_metric_value < self.best_metric_value:
            is_better = True

        if is_better:
            self.best_metric_value = monitored_metric_value
            self.steps_to_best = self.global_step
            self.epoch_of_best = self.current_epoch
            self.seconds_to_best = time.perf_counter() - self.run_start
        return is_better

    def finalize(
        self,
        preprocess_seconds: Optional[float] = None,
        disk_bytes: Optional[int] = None,
        batch_size: Optional[int] = None,
        trainable_params: Optional[int] = None,
        stop_reason: Optional[str] = None,
    ) -> dict[str, Any]:
        self.run_end = time.perf_counter()
        gpu_name, _ = self._query_gpu()

        summary = {
            "run_name": self.run_name,
            "host": platform.node(),
            "gpu_type": gpu_name,
            "batch_size": batch_size,
            "patch_size": self.patch_size,
            "upscale_factor": self.upscale_factor,
            "trainable_parameters": trainable_params,
            "total_wall_clock_seconds": self.run_end - self.run_start,
            "epochs_ran": len(self.epoch_metrics),
            "epoch_of_best": self.epoch_of_best,
            "steps_to_best": self.steps_to_best,
            "seconds_to_best": self.seconds_to_best,
            "peak_cpu_ram_gb": self.cpu_ram_peak_bytes / (1024**3),
            "peak_gpu_vram_gb": (self.gpu_vram_peak_bytes / (1024**3)) if self.gpu_vram_peak_bytes > 0 else None,
            "preprocess_seconds": preprocess_seconds,
            "disk_burden_gb": (disk_bytes / (1024**3)) if disk_bytes is not None else None,
            "stop_reason": stop_reason,
        }

        summary_path = self.output_dir / f"{self.run_name}_training_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        epoch_csv_path = self.output_dir / f"{self.run_name}_epoch_metrics.csv"
        with epoch_csv_path.open("w", newline="", encoding="utf-8") as f:
            fieldnames = list(EpochMetric.__dataclass_fields__.keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.epoch_metrics:
                writer.writerow(asdict(row))

        return summary


def count_trainable_parameters(model: Any) -> Optional[int]:
    """Best-effort trainable parameter count that never raises."""
    if model is None:
        return None

    target = getattr(model, "net", model)
    target = getattr(target, "module", target)
    parameters = getattr(target, "parameters", None)
    if not callable(parameters):
        return None

    try:
        return int(sum(p.numel() for p in parameters() if getattr(p, "requires_grad", False)))
    except Exception:
        return None

def directory_size_bytes(path: str | Path) -> int:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())

## for INFERENCE
def _to_mb_gb(n_bytes: int | float) -> dict[str, float]:
    b = float(max(0.0, n_bytes))
    return {
        "bytes": b,
        "mb": b / (1024.0 ** 2),
        "gb": b / (1024.0 ** 3),
    }


def _cpu_peak_bytes() -> int:
    if psutil is not None:
        return int(psutil.Process().memory_info().rss)

    # Linux fallback without psutil
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss * 1024)  # ru_maxrss is KB on Linux


def start_inference_record(
    *,
    model_name: str,
    input_dir: Union[str, Path],
    extra_config: Optional[dict] = None,
    run_json: Optional[Union[str, Path]] = None,    
) -> dict:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rec = {
        "model_name": model_name,
        "input_dir": str(Path(input_dir).expanduser().resolve()),
        "hostname": socket.gethostname(),
        "timestamp_start_local": datetime.now().isoformat(timespec="seconds"),
        "_wall_start_s": time.perf_counter(),
        "_proc_start_s": time.process_time(),
        "config": extra_config or {},
    }
    if run_json is not None:
        rec["run_json"] = str(Path(run_json).expanduser().resolve())
    return rec
  
def finish_inference_record(
    rec: dict,
    *,
    n_images: int,
    outputs: list[str],
) -> dict:
    wall_elapsed_s = max(0.0, time.perf_counter() - float(rec.pop("_wall_start_s", time.perf_counter())))
    proc_elapsed_s = max(0.0, time.process_time() - float(rec.pop("_proc_start_s", time.process_time())))

    rec["timestamp_end_local"] = datetime.now().isoformat(timespec="seconds")
    rec["n_images"] = int(n_images)
    rec["outputs"] = list(map(str, outputs))
    rec["wall_elapsed_s"] = wall_elapsed_s
    rec["process_cpu_s"] = proc_elapsed_s
    rec["images_per_s"] = (float(n_images) / wall_elapsed_s) if wall_elapsed_s > 0 else None
    rec["ms_per_image"] = ((wall_elapsed_s * 1000.0) / float(n_images)) if n_images > 0 else None

    cpu_bytes = _cpu_peak_bytes()
    rec["cpu_memory"] = _to_mb_gb(cpu_bytes)

    if torch.cuda.is_available():
        dev = torch.cuda.current_device()
        alloc_b = float(torch.cuda.max_memory_allocated(dev))
        reserv_b = float(torch.cuda.max_memory_reserved(dev))
        rec["gpu_memory"] = {
            "device_name": torch.cuda.get_device_name(dev),
            "max_allocated": _to_mb_gb(alloc_b),
            "max_reserved": _to_mb_gb(reserv_b),
        }
    else:
        rec["gpu_memory"] = None
    return rec


def write_inference_record(rec: dict, out_path: Union[str, Path]) -> Path:
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=2, default=str)
    print(f"[INFO] wrote inference record: {out_path}")
    return out_path


def joint_measure_compute(
    *,
    rec: dict,
    n_images: int,
    outputs: list[str],
    out_path: Union[str, Path],
) -> tuple[dict, Path]:
    rec = finish_inference_record(rec, n_images=n_images, outputs=outputs)
    out_path = write_inference_record(rec, out_path=out_path)
    return rec, out_path
  
# -----------------------------------------------------------------------------
# Inference benchmarking helpers
# -----------------------------------------------------------------------------
# These utilities intentionally time arbitrary callables instead of importing
# Cellpose-SAM, StarDist, micro-SAM, or the in-house U-Net stack directly.  This
# keeps the benchmark harness fair: every strategy is measured through the exact
# existing "run" function used in production, with identical warmup/repeat/GPU
# synchronization behavior.

@dataclass
class InferenceBenchmarkConfig:
    """Configuration for fair deep-learning inference timing.

    warmup_runs are excluded from reported timing so CUDA kernels, cuDNN
    autotuning, model caches, and file-system caches have settled before the
    measured repeats.  synchronize_cuda mirrors standard GPU benchmarking best
    practice: CUDA work is asynchronous, so timestamps must bracket explicit
    synchronization to measure actual inference time.
    """

    warmup_runs: int = 2
    repeat_runs: int = 5
    synchronize_cuda: bool = True
    empty_cuda_cache: bool = False
    collect_gpu_with_nvidia_smi: bool = True
    collect_gpu_with_tensorflow: bool = True

@dataclass
class InferenceBenchmarkResult:
    """A single row for a bioimaging segmentation compute comparison table."""

    strategy: str
    stage: str
    input_scope: str
    n_inputs: int
    batch_size: Optional[int]
    device: str
    gpu_name: Optional[str]
    warmup_runs: int
    repeat_runs: int
    wall_time_mean_s: float
    wall_time_median_s: float
    wall_time_std_s: float
    wall_time_min_s: float
    wall_time_max_s: float
    process_cpu_time_mean_s: float
    throughput_inputs_per_s: Optional[float]
    ms_per_input: Optional[float]
    peak_cpu_ram_gb: float
    peak_gpu_allocated_gb: Optional[float]
    peak_gpu_reserved_gb: Optional[float]
    nvidia_smi_gpu_vram_peak_gb: Optional[float]
    gpu_query_note: Optional[str]
    output_path: Optional[str]
    notes: Optional[str] = None


def _cuda_sync_if_needed(enabled: bool) -> None:
    if enabled and torch.cuda.is_available():
        torch.cuda.synchronize()


def _safe_cuda_reset(empty_cache: bool = False) -> None:
    if not torch.cuda.is_available():
        return
    if empty_cache:
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _infer_device_label() -> str:
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    return "cpu"


def _query_nvidia_smi_for_current_process() -> tuple[Optional[str], Optional[float], Optional[str]]:
    """Best-effort current-process VRAM query, with total-GPU fallback."""

    disable_nvml = os.getenv("ZF_DISABLE_NVML", "").strip().lower() in {"1", "true", "yes", "y"}
    if disable_nvml:
        return None, None, "disabled_by_env"

    gpu_name = None
    name_cmd = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    proc_name = subprocess.run(name_cmd, check=False, capture_output=True, text=True)
    if proc_name.returncode == 0:
        lines = [x.strip() for x in proc_name.stdout.splitlines() if x.strip()]
        if lines:
            gpu_name = lines[0]

    pid = os.getpid()
    mem_cmd = [
        "nvidia-smi",
        "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]
    proc_mem = subprocess.run(mem_cmd, check=False, capture_output=True, text=True)
    if proc_mem.returncode == 0:
        used_mib = 0
        found = False
        for line in proc_mem.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                row_pid = int(parts[0])
                row_mib = int(parts[1])
            except ValueError:
                continue
            if row_pid == pid:
                used_mib += row_mib
                found = True
        if found:
            return gpu_name, used_mib / 1024.0, "pid_specific"

    fallback_cmd = ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"]
    proc_fallback = subprocess.run(fallback_cmd, check=False, capture_output=True, text=True)
    if proc_fallback.returncode != 0:
        return gpu_name, None, "unavailable"
    lines = [x.strip() for x in proc_fallback.stdout.splitlines() if x.strip()]
    if not lines:
        return gpu_name, None, "unavailable"
    try:
        fallback_gpu_name, used_mib = [p.strip() for p in lines[0].split(",", maxsplit=1)]
        return fallback_gpu_name or gpu_name, int(used_mib) / 1024.0, "fallback_total_gpu"
    except (ValueError, IndexError):
        return gpu_name, None, "unavailable"

def _tensorflow_gpu_memory_enabled(strategy: str, enabled: bool) -> bool:
    if not enabled:
        return False
    env_value = os.getenv("ZF_COLLECT_TENSORFLOW_GPU_MEMORY", "").strip().lower()
    if env_value in {"0", "false", "no", "n"}:
        return False
    if env_value in {"1", "true", "yes", "y"}:
        return True
    return strategy.strip().lower().replace("_", "-") == "stardist"


def _loaded_tensorflow_module() -> Any:
    """Return the already-loaded TensorFlow module without importing it."""

    return sys.modules.get("tensorflow")


def _tensorflow_gpu_memory_device(tf_module: Any) -> Optional[str]:
    device_name = os.getenv("ZF_TENSORFLOW_GPU_MEMORY_DEVICE", "GPU:0").strip()
    logical_gpus = tf_module.config.list_logical_devices("GPU")
    if not logical_gpus:
        return None
    available_names = {device.name for device in logical_gpus}
    full_name = f"/device:{device_name}" if not device_name.startswith("/device:") else device_name
    if full_name in available_names:
        return device_name
    return logical_gpus[0].name.replace("/device:", "")


def _safe_tensorflow_reset_memory_stats(strategy: str, enabled: bool) -> Optional[str]:
    """Best-effort reset for TensorFlow peak memory stats when TF is loaded."""

    if not _tensorflow_gpu_memory_enabled(strategy, enabled):
        return None
    tf_module = _loaded_tensorflow_module()
    if tf_module is None:
        return "tensorflow_not_loaded"
    experimental = getattr(tf_module.config, "experimental", None)
    if experimental is None or not hasattr(experimental, "reset_memory_stats"):
        return "tensorflow_reset_memory_stats_unavailable"
    device = _tensorflow_gpu_memory_device(tf_module)
    if device is None:
        return "tensorflow_no_gpu"
    try:
        experimental.reset_memory_stats(device)
    except (ValueError, RuntimeError) as exc:
        return f"tensorflow_reset_memory_stats_unavailable:{type(exc).__name__}"
    return "tensorflow_reset_memory_stats"


def _query_tensorflow_peak_gpu_memory_gb(strategy: str, enabled: bool) -> tuple[Optional[float], Optional[str]]:
    """Return TensorFlow peak GPU memory in GB when available.

    TensorFlow exposes current/peak allocator bytes via
    ``tf.config.experimental.get_memory_info``. This is the closest analogue to
    PyTorch's allocated peak for StarDist; TensorFlow does not expose a direct
    reserved-memory counterpart here, so callers should keep reserved memory as
    ``None`` and use nvidia-smi for process-level VRAM.
    """

    if not _tensorflow_gpu_memory_enabled(strategy, enabled):
        return None, None
    tf_module = _loaded_tensorflow_module()
    if tf_module is None:
        return None, "tensorflow_not_loaded"
    experimental = getattr(tf_module.config, "experimental", None)
    if experimental is None or not hasattr(experimental, "get_memory_info"):
        return None, "tensorflow_get_memory_info_unavailable"
    device = _tensorflow_gpu_memory_device(tf_module)
    if device is None:
        return None, "tensorflow_no_gpu"
    try:
        info = experimental.get_memory_info(device)
    except (ValueError, RuntimeError) as exc:
        return None, f"tensorflow_get_memory_info_unavailable:{type(exc).__name__}"
    peak_bytes = info.get("peak")
    if peak_bytes is None:
        return None, "tensorflow_peak_unavailable"
    return float(peak_bytes) / (1024.0 ** 3), "tensorflow_get_memory_info_peak"

def benchmark_inference_callable(
    *,
    run_fn: Any,
    strategy: str,
    stage: str,
    input_scope: str,
    n_inputs: int,
    batch_size: Optional[int] = None,
    output_path: Optional[Union[str, Path]] = None,
    config: Optional[InferenceBenchmarkConfig] = None,
    notes: Optional[str] = None,
) -> tuple[InferenceBenchmarkResult, Any]:
    """Benchmark an existing segmentation/preprocessing run function.

    Parameters
    ----------
    run_fn:
        Zero-argument callable that invokes the existing production run function
        for one complete pass over the selected inputs.  It may close over model
        objects and paths for U-Net, Cellpose-SAM, StarDist, or micro-SAM.
    strategy:
        Table strategy label, e.g. "u-net", "cellpose-sam", "stardist", or
        "microsam".
    stage:
        Pipeline stage label, e.g. "cht_segmentation", "cht_patching", or
        "hspc_segmentation".
    input_scope:
        Fair comparison scope: "patch", "full_img", or "cht_crop".
    n_inputs:
        Number of patches/images/crops processed by one run_fn call.

    Returns the aggregate table row plus the final measured run_fn return value.
    """

    cfg = config or InferenceBenchmarkConfig()
    repeat_runs = max(1, int(cfg.repeat_runs))
    warmup_runs = max(0, int(cfg.warmup_runs))

    for _ in range(warmup_runs):
        _cuda_sync_if_needed(cfg.synchronize_cuda)
        run_fn()
        _cuda_sync_if_needed(cfg.synchronize_cuda)

    wall_times: list[float] = []
    cpu_times: list[float] = []
    last_output: Any = None
    peak_cpu_bytes = 0
    peak_smi_gb: Optional[float] = None
    peak_tensorflow_gb: Optional[float] = None    
    gpu_name_smi: Optional[str] = None
    gpu_query_note: Optional[str] = None

    _safe_cuda_reset(empty_cache=bool(cfg.empty_cuda_cache))
    tf_reset_note = _safe_tensorflow_reset_memory_stats(strategy, bool(cfg.collect_gpu_with_tensorflow))
    if tf_reset_note is not None:
        gpu_query_note = tf_reset_note    
    for _ in range(repeat_runs):
        _cuda_sync_if_needed(cfg.synchronize_cuda)
        start_wall = time.perf_counter()
        start_cpu = time.process_time()
        last_output = run_fn()
        _cuda_sync_if_needed(cfg.synchronize_cuda)
        wall_times.append(time.perf_counter() - start_wall)
        cpu_times.append(time.process_time() - start_cpu)
        peak_cpu_bytes = max(peak_cpu_bytes, _cpu_peak_bytes())
        if cfg.collect_gpu_with_nvidia_smi:
            gpu_name_smi, smi_gb, gpu_query_note = _query_nvidia_smi_for_current_process()
            if smi_gb is not None:
                peak_smi_gb = max(peak_smi_gb or 0.0, smi_gb)
        tf_peak_gb, tf_note = _query_tensorflow_peak_gpu_memory_gb(strategy, bool(cfg.collect_gpu_with_tensorflow))
        if tf_peak_gb is not None:
            peak_tensorflow_gb = max(peak_tensorflow_gb or 0.0, tf_peak_gb)
        if tf_note is not None:
            gpu_query_note = f"{gpu_query_note};{tf_note}" if gpu_query_note else tf_note
            
    wall_arr = list(map(float, wall_times))
    cpu_arr = list(map(float, cpu_times))
    mean_wall = sum(wall_arr) / len(wall_arr)
    sorted_wall = sorted(wall_arr)
    mid = len(sorted_wall) // 2
    median_wall = sorted_wall[mid] if len(sorted_wall) % 2 else (sorted_wall[mid - 1] + sorted_wall[mid]) / 2.0
    std_wall = (sum((x - mean_wall) ** 2 for x in wall_arr) / len(wall_arr)) ** 0.5
    mean_cpu = sum(cpu_arr) / len(cpu_arr)

    peak_alloc_gb = None
    peak_reserved_gb = None
    gpu_name = gpu_name_smi
    if torch.cuda.is_available():
        dev = torch.cuda.current_device()
        gpu_name = torch.cuda.get_device_name(dev)
        peak_alloc_gb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
        peak_reserved_gb = float(torch.cuda.max_memory_reserved(dev)) / (1024.0 ** 3)
    if peak_tensorflow_gb is not None and (strategy.strip().lower().replace("_", "-") == "stardist" or peak_alloc_gb is None):
        peak_alloc_gb = peak_tensorflow_gb
        
    result = InferenceBenchmarkResult(
        strategy=str(strategy),
        stage=str(stage),
        input_scope=str(input_scope),
        n_inputs=int(n_inputs),
        batch_size=batch_size,
        device=_infer_device_label(),
        gpu_name=gpu_name,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        wall_time_mean_s=mean_wall,
        wall_time_median_s=median_wall,
        wall_time_std_s=std_wall,
        wall_time_min_s=min(wall_arr),
        wall_time_max_s=max(wall_arr),
        process_cpu_time_mean_s=mean_cpu,
        throughput_inputs_per_s=(float(n_inputs) / mean_wall) if mean_wall > 0 and n_inputs > 0 else None,
        ms_per_input=((mean_wall * 1000.0) / float(n_inputs)) if n_inputs > 0 else None,
        peak_cpu_ram_gb=float(peak_cpu_bytes) / (1024.0 ** 3),
        peak_gpu_allocated_gb=peak_alloc_gb,
        peak_gpu_reserved_gb=peak_reserved_gb,
        nvidia_smi_gpu_vram_peak_gb=peak_smi_gb,
        gpu_query_note=gpu_query_note,
        output_path=str(output_path) if output_path is not None else None,
        notes=notes,
    )
    return result, last_output

def benchmark_existing_segmentation_run(
    *,
    run_fn: Any,
    model_name: str,
    input_scope: str,
    n_inputs: int,
    stage: str = "hspc_segmentation",
    batch_size: Optional[int] = None,
    output_path: Optional[Union[str, Path]] = None,
    config: Optional[InferenceBenchmarkConfig] = None,
    notes: Optional[str] = None,
) -> tuple[InferenceBenchmarkResult, Any]:
    """Convenience wrapper for U-Net, Cellpose-SAM, StarDist, or micro-SAM runs."""

    normalized = model_name.strip().lower().replace("_", "-")
    if normalized not in {"u-net", "unet", "cellpose-sam", "stardist", "microsam", "micro-sam"}:
        raise ValueError(
            "model_name should be one of u-net, cellpose-sam, stardist, or microsam "
            f"for the comparison table; got {model_name!r}."
        )
    if normalized == "unet":
        normalized = "u-net"
    if normalized == "micro-sam":
        normalized = "microsam"
    return benchmark_inference_callable(
        run_fn=run_fn,
        strategy=normalized,
        stage=stage,
        input_scope=input_scope,
        n_inputs=n_inputs,
        batch_size=batch_size,
        output_path=output_path,
        config=config,
        notes=notes,
    )


def write_benchmark_table(
    rows: list[InferenceBenchmarkResult],
    out_csv: Union[str, Path],
    out_json: Optional[Union[str, Path]] = None,
) -> tuple[Path, Optional[Path]]:
    """Write benchmark rows as a manuscript-style CSV and optional JSON."""

    out_csv = Path(out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(InferenceBenchmarkResult.__dataclass_fields__.keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    json_path = None
    if out_json is not None:
        json_path = Path(out_json).expanduser().resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("w", encoding="utf-8") as f:
            json.dump([asdict(row) for row in rows], f, indent=2, default=str)
    return out_csv, json_path
