"""Generic CPU benchmark protocol shared across TF-IDF, fp32, and INT8 ONNX models."""

from __future__ import annotations

import os
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import psutil


def get_hardware_info() -> dict[str, Any]:
    """Return CPU model, logical/physical core counts, and total RAM in GB."""
    mem = psutil.virtual_memory()
    return {
        "cpu_model": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gb": round(mem.total / (1024**3), 2),
    }


def measure_dir_or_file_size_mb(path: Path) -> float:
    """Return size on disk in MB for a file or directory."""
    if not path.exists():
        raise FileNotFoundError(f"Artifact path not found: {path}")
    if path.is_file():
        return round(path.stat().st_size / (1024**2), 4)
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total_bytes / (1024**2), 4)


def run_cpu_benchmark(
    predict_fn: Callable[[list[str]], Any],
    sample_texts: list[str],
    artifact_path: Path,
    num_threads: int = 4,
    warmup_runs: int = 20,
    timed_runs: int = 200,
    batch_sizes: tuple[int, ...] = (1, 32),
) -> dict[str, Any]:
    """Run the standardized CPU latency, throughput, size, and RSS memory benchmark."""
    if not sample_texts:
        raise ValueError("sample_texts must be non-empty.")

    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)

    process = psutil.Process(os.getpid())
    peak_rss_bytes = process.memory_info().rss

    batch_results: dict[str, dict[str, float]] = {}
    for batch_size in batch_sizes:
        batch = [sample_texts[i % len(sample_texts)] for i in range(batch_size)]

        for _ in range(warmup_runs):
            predict_fn(batch)

        latencies_ms: list[float] = []
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            predict_fn(batch)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)
            rss = process.memory_info().rss
            if rss > peak_rss_bytes:
                peak_rss_bytes = rss

        arr = np.array(latencies_ms, dtype=np.float64)
        total_time_s = float(arr.sum() / 1000.0)
        throughput = (batch_size * timed_runs) / total_time_s if total_time_s > 0 else 0.0

        batch_results[f"batch_{batch_size}"] = {
            "batch_size": batch_size,
            "timed_runs": timed_runs,
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "mean_ms": round(float(arr.mean()), 4),
            "throughput_samples_per_sec": round(throughput, 2),
        }

    return {
        "protocol": {
            "num_threads": num_threads,
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "batch_sizes": list(batch_sizes),
        },
        "hardware": get_hardware_info(),
        "model_size_mb": measure_dir_or_file_size_mb(artifact_path),
        "peak_rss_mb": round(peak_rss_bytes / (1024**2), 2),
        "batches": batch_results,
    }
