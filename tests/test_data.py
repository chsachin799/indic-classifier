"""Unit tests for data loading and split utilities (no network calls)."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.data.load import TextSample, records_to_samples
from src.data.splits import load_split_ids, save_split_ids, verify_disjoint_splits

LABEL_NAMES = ["alarm_set", "datetime_query", "weather_query"]


def _synthetic_rows() -> list[dict[str, object]]:
    return [
        {"id": "1", "locale": "hi-IN", "intent": 0, "utt": "सुबह 7 बजे का अलार्म लगाओ"},
        {"id": "1", "locale": "hi-IN", "intent": 0, "utt": "सुबह 7 बजे का अलार्म लगाओ"},
        {"id": "2", "locale": "hi-IN", "intent": 1, "utt": "अभी क्या समय हुआ है"},
        {"id": "3", "locale": "hi-IN", "intent": 2, "utt": "आज मौसम कैसा है"},
    ]


def test_records_to_samples_deduplicates_and_maps_labels() -> None:
    samples = records_to_samples(_synthetic_rows(), LABEL_NAMES)
    assert len(samples) == 3
    assert samples[0] == TextSample(
        sample_id="1",
        text="सुबह 7 बजे का अलार्म लगाओ",
        label=0,
        label_name="alarm_set",
    )
    assert samples[2].label_name == "weather_query"


def test_save_and_load_split_ids_roundtrip(tmp_path: Path) -> None:
    samples = records_to_samples(_synthetic_rows(), LABEL_NAMES)
    splits = {
        "train": samples[:2],
        "validation": samples[2:],
        "test": [],
    }
    out = tmp_path / "split_ids.json"
    save_split_ids(splits, out)
    loaded = load_split_ids(out)
    assert loaded == {"train": ["1", "2"], "validation": ["3"], "test": []}


def test_verify_disjoint_splits_passes_and_catches_leakage() -> None:
    samples = records_to_samples(_synthetic_rows(), LABEL_NAMES)
    verify_disjoint_splits({"train": samples[:2], "validation": samples[2:]})

    with pytest.raises(ValueError, match="appears in both"):
        verify_disjoint_splits({"train": samples[:2], "test": samples[1:2]})
