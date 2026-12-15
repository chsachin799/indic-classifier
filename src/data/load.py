"""Dataset loading utilities for MASSIVE (hi-IN)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import DatasetDict, load_dataset

DATASET_ID = "AmazonScience/massive"
DATASET_CONFIG = "default"
DATASET_REVISION = "ed58ac423a2f4121720918bf5301577edce4ffd3"  # refs/convert/parquet
DEFAULT_LOCALE = "hi-IN"


@dataclass(frozen=True)
class TextSample:
    """A single intent-classification example."""

    sample_id: str
    text: str
    label: int
    label_name: str


def load_massive_locale(
    locale: str = DEFAULT_LOCALE,
    revision: str = DATASET_REVISION,
) -> tuple[dict[str, list[TextSample]], list[str]]:
    """Load MASSIVE for a single locale from the Hub parquet revision.

    Uses the `refs/convert/parquet` revision because `datasets>=4.0` no longer
    executes dataset loading scripts (`massive.py`).
    """
    raw: DatasetDict = load_dataset(DATASET_ID, DATASET_CONFIG, revision=revision)
    label_names: list[str] = list(raw["train"].features["intent"].names)

    splits: dict[str, list[TextSample]] = {}
    for split_name in ("train", "validation", "test"):
        filtered = raw[split_name].filter(lambda row: row["locale"] == locale)
        splits[split_name] = records_to_samples(filtered, label_names)
    return splits, label_names


def records_to_samples(
    records: Any,
    label_names: list[str],
) -> list[TextSample]:
    """Convert an iterable of MASSIVE records into deduplicated TextSample items."""
    seen_ids: set[str] = set()
    samples: list[TextSample] = []
    for row in records:
        sample_id = str(row["id"])
        if sample_id in seen_ids:
            continue
        seen_ids.add(sample_id)
        label = int(row["intent"])
        samples.append(
            TextSample(
                sample_id=sample_id,
                text=str(row["utt"]),
                label=label,
                label_name=label_names[label],
            )
        )
    return samples
