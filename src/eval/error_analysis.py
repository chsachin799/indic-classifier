"""Error analysis: top confused class pairs and weakest classes by F1."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.data.load import load_massive_locale


def analyze_errors(
    preds_path: Path,
    results_path: Path,
    output_path: Path,
    top_k_pairs: int = 10,
    weakest_k: int = 5,
    examples_per_group: int = 3,
) -> dict[str, Any]:
    """Summarize top confused pairs and weakest classes from validation predictions."""
    preds: list[dict[str, Any]] = json.loads(preds_path.read_text(encoding="utf-8"))
    results: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))
    per_class_f1: dict[str, float] = results["validation"]["per_class_f1"]

    _, label_names = load_massive_locale()

    confused_counts: Counter[tuple[str, str]] = Counter()
    confused_examples: dict[tuple[str, str], list[dict[str, str]]] = {}
    weak_examples: dict[str, list[dict[str, str]]] = {}

    for row in preds:
        t_idx = int(row["true_label"])
        p_idx = int(row["pred_label"])
        if t_idx == p_idx:
            continue
        t_name = label_names[t_idx]
        p_name = label_names[p_idx]
        pair = (t_name, p_name)
        confused_counts[pair] += 1
        confused_examples.setdefault(pair, [])
        if len(confused_examples[pair]) < examples_per_group:
            confused_examples[pair].append({"id": row["id"], "text": row["text"]})

        weak_examples.setdefault(t_name, [])
        if len(weak_examples[t_name]) < examples_per_group:
            weak_examples[t_name].append(
                {"id": row["id"], "text": row["text"], "predicted_as": p_name}
            )

    top_pairs = [
        {
            "true_label": pair[0],
            "pred_label": pair[1],
            "count": count,
            "examples": confused_examples[pair],
        }
        for pair, count in confused_counts.most_common(top_k_pairs)
    ]

    sorted_classes = sorted(per_class_f1.items(), key=lambda kv: kv[1])[:weakest_k]
    weakest_classes = [
        {
            "label": name,
            "f1": round(score, 4),
            "examples": weak_examples.get(name, []),
        }
        for name, score in sorted_classes
    ]

    summary = {
        "top_confused_pairs": top_pairs,
        "weakest_classes": weakest_classes,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run error analysis on validation predictions.")
    parser.add_argument(
        "--preds", type=Path, default=Path("results/baseline_tfidf_val_preds.json")
    )
    parser.add_argument("--results", type=Path, default=Path("results/baseline_tfidf.json"))
    parser.add_argument(
        "--output", type=Path, default=Path("results/baseline_tfidf_error_analysis.json")
    )
    args = parser.parse_args()

    summary = analyze_errors(args.preds, args.results, args.output)
    print("Top 5 confused pairs:")
    for item in summary["top_confused_pairs"][:5]:
        print(f"  {item['true_label']} -> {item['pred_label']}: {item['count']}")
    print("5 weakest classes:")
    for item in summary["weakest_classes"]:
        print(f"  {item['label']}: F1={item['f1']:.4f}")


if __name__ == "__main__":
    main()
