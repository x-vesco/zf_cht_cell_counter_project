### CODE IS WRITTEN BY CODEX -- Xavier read it and reviewed with docs
from __future__ import annotations

import csv
import json
import os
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
        rss = psutil.Process(os.getpid()).memory_info().rss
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
) -> dict:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    return {
        "model_name": model_name,
        "input_dir": str(Path(input_dir).expanduser().resolve()),
        "hostname": socket.gethostname(),
        "timestamp_start_local": datetime.now().isoformat(timespec="seconds"),
        "_wall_start_s": time.perf_counter(),
        "_proc_start_s": time.process_time(),
        "config": extra_config or {},
    }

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
