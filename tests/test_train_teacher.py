"""Unit tests for teacher training CLI parsing and artifact saving (no GPU/torch)."""

from __future__ import annotations

import json
from pathlib import Path

from src.data.load import TextSample
from src.models.train_teacher import (
    compute_class_support,
    parse_args,
    save_teacher_artifacts,
)


def test_parse_args_defaults_and_overrides() -> None:
    args = parse_args(["--backbone", "xlm-roberta-base", "--lr", "2e-5", "--epochs", "3"])
    assert args.backbone == "xlm-roberta-base"
    assert args.lr == 2e-5
    assert args.epochs == 3
    assert args.seed == 42
    assert args.max_len == 64


def test_compute_class_support() -> None:
    samples = [
        TextSample("1", "a", 0, "c0"),
        TextSample("2", "b", 0, "c0"),
        TextSample("3", "c", 2, "c2"),
    ]
    support = compute_class_support(samples, ["c0", "c1", "c2"])
    assert support == {"c0": 2, "c1": 0, "c2": 1}


def test_save_teacher_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "teacher_out"
    save_teacher_artifacts(
        out_dir,
        metrics_payload={"validation": {"macro_f1": 0.9}},
        val_preds_payload=[{"id": "1", "text": "hi", "true_label": 0, "pred_label": 0}],
    )
    assert json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))["validation"][
        "macro_f1"
    ] == 0.9
    assert len(json.loads((out_dir / "val_preds.json").read_text(encoding="utf-8"))) == 1
