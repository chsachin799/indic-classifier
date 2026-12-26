"""Compare two sets of validation predictions (e.g., TF-IDF vs. MuRIL teacher)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def compare_predictions(
    baseline_preds_path: Path,
    model_preds_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Compute agreement/disagreement counts on validation predictions."""
    baseline: list[dict[str, Any]] = json.loads(baseline_preds_path.read_text(encoding="utf-8"))
    model: list[dict[str, Any]] = json.loads(model_preds_path.read_text(encoding="utf-8"))
    model_by_id = {row["id"]: row for row in model}

    both_right = 0
    both_wrong = 0
    model_fixed = 0
    model_broke = 0

    for row in baseline:
        other = model_by_id[row["id"]]
        b_ok = row["pred_label"] == row["true_label"]
        m_ok = other["pred_label"] == other["true_label"]
        if b_ok and m_ok:
            both_right += 1
        elif not b_ok and not m_ok:
            both_wrong += 1
        elif not b_ok and m_ok:
            model_fixed += 1
        else:
            model_broke += 1

    summary = {
        "split": "validation",
        "n": len(baseline),
        "both_right": both_right,
        "both_wrong": both_wrong,
        "muril_fixed": model_fixed,
        "muril_broke": model_broke,
        "net": model_fixed - model_broke,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare validation predictions of two models.")
    parser.add_argument(
        "--baseline", type=Path, default=Path("results/baseline_tfidf_val_preds.json")
    )
    parser.add_argument(
        "--model", type=Path, default=Path("results/kaggle_outputs/muril_1e-4/val_preds.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/tfidf_vs_muril_error_analysis.json")
    )
    args = parser.parse_args()
    summary = compare_predictions(args.baseline, args.model, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
