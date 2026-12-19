"""Unit tests for app preprocessing, top-k, and results table logic (no model download)."""

from __future__ import annotations

import numpy as np
import pytest
from app.app import build_results_table, compute_top_k, preprocess_text


def test_preprocess_text_strips_and_rejects_empty() -> None:
    assert preprocess_text("  लाइट्स को बंद कर दो  ") == "लाइट्स को बंद कर दो"
    with pytest.raises(ValueError):
        preprocess_text("   ")


def test_compute_top_k_returns_sorted_probabilities() -> None:
    logits = np.array([[0.1, 2.5, 1.0, -1.0]])
    id2label = {0: "a", 1: "b", 2: "c", 3: "d"}
    top3 = compute_top_k(logits, id2label, k=3)
    assert len(top3) == 3
    assert [lbl for lbl, _ in top3] == ["b", "c", "a"]
    assert top3[0][1] > top3[1][1] > top3[2][1]
    assert sum(p for _, p in top3) <= 1.0001


def test_build_results_table_loads_json() -> None:
    rows = build_results_table()
    assert len(rows) == 5
    systems = [r[0] for r in rows]
    assert systems == [
        "baseline_tfidf",
        "teacher_fp32",
        "teacher_int8",
        "student_ce_int8",
        "student_kd_int8",
    ]
