"""Unit tests for shared evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.eval.metrics import (
    compute_classification_metrics,
    get_environment_metadata,
    log_test_access,
)


def test_compute_classification_metrics_perfect_and_partial() -> None:
    labels = ["a", "b", "c"]
    res = compute_classification_metrics([0, 1, 2], [0, 1, 2], labels)
    assert res["accuracy"] == 1.0
    assert res["macro_f1"] == 1.0
    assert res["num_samples"] == 3
    assert res["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    res2 = compute_classification_metrics([0, 1, 2], [0, 0, 2], labels)
    assert res2["accuracy"] == pytest.approx(2 / 3)
    assert res2["per_class_f1"]["b"] == 0.0
    assert res2["per_class_f1"]["c"] == 1.0


def test_compute_classification_metrics_validates_inputs() -> None:
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_classification_metrics([0, 1], [0], ["a", "b"])
    with pytest.raises(ValueError, match="empty"):
        compute_classification_metrics([], [], ["a", "b"])


def test_environment_metadata_and_test_access_log(tmp_path: Path) -> None:
    meta = get_environment_metadata(seed=42)
    assert meta["seed"] == 42
    assert "python_version" in meta

    log_file = tmp_path / "test_access_log.jsonl"
    log_test_access("dummy_model", Path("results/dummy.json"), log_path=log_file)
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert "dummy_model" in lines[0]
