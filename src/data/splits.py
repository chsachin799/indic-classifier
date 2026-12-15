"""Deterministic split verification and persistence."""

from __future__ import annotations

import json
from pathlib import Path

from src.data.load import TextSample


def save_split_ids(
    splits: dict[str, list[TextSample]],
    output_path: Path,
) -> None:
    """Save split sample IDs to JSON for reproducibility."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        split_name: [s.sample_id for s in samples]
        for split_name, samples in splits.items()
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_split_ids(input_path: Path) -> dict[str, list[str]]:
    """Load saved split sample IDs from JSON."""
    return json.loads(input_path.read_text(encoding="utf-8"))


def verify_disjoint_splits(splits: dict[str, list[TextSample]]) -> None:
    """Raise ValueError if any sample ID appears in more than one split."""
    seen: dict[str, str] = {}
    for split_name, samples in splits.items():
        for sample in samples:
            if sample.sample_id in seen:
                prev = seen[sample.sample_id]
                raise ValueError(
                    f"Sample ID {sample.sample_id} appears in both '{prev}' and '{split_name}'"
                )
            seen[sample.sample_id] = split_name
