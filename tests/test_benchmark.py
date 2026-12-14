"""Unit tests for CPU benchmark helpers (synthetic data, no downloads)."""

from __future__ import annotations

from pathlib import Path

from src.bench.cpu_benchmark import (
    get_hardware_info,
    measure_dir_or_file_size_mb,
    run_cpu_benchmark,
)


def test_hardware_info_and_size(tmp_path: Path) -> None:
    hw = get_hardware_info()
    assert hw["total_ram_gb"] > 0
    assert hw["logical_cores"] >= 1

    dummy_file = tmp_path / "model.bin"
    dummy_file.write_bytes(b"x" * 1024 * 1024)
    assert measure_dir_or_file_size_mb(dummy_file) == 1.0


def test_run_cpu_benchmark_protocol(tmp_path: Path) -> None:
    dummy_file = tmp_path / "model.bin"
    dummy_file.write_bytes(b"abc")

    def dummy_predict(texts: list[str]) -> list[int]:
        return [0] * len(texts)

    out = run_cpu_benchmark(
        predict_fn=dummy_predict,
        sample_texts=["hello", "world"],
        artifact_path=dummy_file,
        num_threads=2,
        warmup_runs=2,
        timed_runs=10,
        batch_sizes=(1, 4),
    )
    assert out["protocol"]["num_threads"] == 2
    assert out["protocol"]["timed_runs"] == 10
    assert "batch_1" in out["batches"]
    assert "batch_4" in out["batches"]
    assert out["batches"]["batch_1"]["p50_ms"] >= 0.0
    assert out["peak_rss_mb"] > 0.0
