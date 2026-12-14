"""Shared evaluation metrics and metadata helpers for all systems."""

from __future__ import annotations

import importlib.metadata
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    label_names: list[str],
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, per-class F1, and confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
    if not y_true:
        raise ValueError("Cannot compute metrics on empty predictions.")

    labels = list(range(len(label_names)))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    per_class_scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_f1 = {
        label_names[idx]: float(score) for idx, score in zip(labels, per_class_scores, strict=True)
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    return {
        "num_samples": len(y_true),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
    }


def get_environment_metadata(seed: int) -> dict[str, Any]:
    """Record seed, Python version, and installed library versions."""
    packages = ["scikit-learn", "datasets", "numpy", "psutil"]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"

    return {
        "seed": seed,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": versions,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def log_test_access(
    system_name: str,
    result_path: Path,
    log_path: Path = Path("results/test_access_log.jsonl"),
) -> None:
    """Append an audit entry whenever the test split is evaluated with --final."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "system": system_name,
        "result_file": str(result_path),
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
