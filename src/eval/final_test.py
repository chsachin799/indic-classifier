"""Phase 6: One-time final test-split evaluation with bootstrap 95% CIs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.data.load import load_massive_locale
from src.eval.metrics import compute_classification_metrics, log_test_access
from src.export.eval_and_bench import eval_on_val, make_onnx_predict_fn

FINALISTS = [
    ("baseline_tfidf", "tfidf", Path("models/baseline_tfidf.joblib")),
    ("teacher_fp32", "onnx", Path("models/teacher_fp32")),
    ("teacher_int8", "onnx", Path("models/teacher_int8")),
    ("student_kd_int8", "onnx", Path("models/student_kd_int8")),
    ("student_ce_int8", "onnx", Path("models/student_ce_int8")),
]


def bootstrap_ci(
    y_true: list[int],
    y_pred: list[int],
    label_names: list[str],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute 95% bootstrap confidence intervals for macro_f1 and accuracy."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = len(yt)
    labels = list(range(len(label_names)))

    f1s = np.empty(n_resamples, dtype=np.float64)
    accs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        yp_b = yp[idx]
        accs[i] = accuracy_score(yt_b, yp_b)
        f1s[i] = f1_score(yt_b, yp_b, labels=labels, average="macro", zero_division=0)

    return {
        "macro_f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
        "accuracy_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one-time Phase 6 final test evaluation.")
    parser.add_argument("--final", action="store_true", help="Confirm one-time test split evaluation.")
    args = parser.parse_args()
    if not args.final:
        raise SystemExit("Refusing to touch test split without --final flag.")

    splits, label_names = load_massive_locale(locale="hi-IN")
    test_samples = splits["test"]
    test_texts = [s.text for s in test_samples]
    y_true = [s.label for s in test_samples]

    out_path = Path("results/phase6_final_test.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for name, kind, artifact in FINALISTS:
        print(f"Running --final on {name} (n={len(test_texts)})...")
        if kind == "tfidf":
            model = joblib.load(artifact)
            preds = model.predict(test_texts).tolist()
            metrics = compute_classification_metrics(y_true, preds, label_names)
        else:
            predict_fn = make_onnx_predict_fn(artifact)
            metrics, preds = eval_on_val(predict_fn, test_texts, y_true, label_names)

        cis = bootstrap_ci(y_true, preds, label_names)
        log_test_access(name, out_path)

        entry = {
            "system": name,
            "num_samples": metrics["num_samples"],
            "macro_f1": round(metrics["macro_f1"], 4),
            "macro_f1_ci95": cis["macro_f1_ci95"],
            "accuracy": round(metrics["accuracy"], 4),
            "accuracy_ci95": cis["accuracy_ci95"],
        }
        results.append(entry)
        print(
            f"  {name:16s} | macro_f1={entry['macro_f1']:.4f} {entry['macro_f1_ci95']} | "
            f"acc={entry['accuracy']:.4f} {entry['accuracy_ci95']}"
        )

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
