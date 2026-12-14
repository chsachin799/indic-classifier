"""TF-IDF (word + char n-grams) + linear model baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.bench.cpu_benchmark import run_cpu_benchmark
from src.data.load import DATASET_REVISION, TextSample, load_massive_locale
from src.eval.metrics import (
    compute_classification_metrics,
    get_environment_metadata,
    log_test_access,
)

DEFAULT_SEED = 42


def build_tfidf_pipeline(
    model_type: str,
    c_value: float,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """Create a word + char_wb TF-IDF pipeline with LogisticRegression or LinearSVC."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    if model_type == "logreg":
        clf: Any = LogisticRegression(C=c_value, max_iter=1000, random_state=seed)
    elif model_type == "linear_svc":
        clf = LinearSVC(C=c_value, random_state=seed)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    return Pipeline([("features", features), ("clf", clf)])


def _extract_xy(samples: list[TextSample]) -> tuple[list[str], list[int]]:
    return [s.text for s in samples], [s.label for s in samples]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate TF-IDF baseline.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=Path("results/baseline_tfidf.json"))
    parser.add_argument("--model-path", type=Path, default=Path("models/baseline_tfidf.joblib"))
    parser.add_argument(
        "--final",
        action="store_true",
        help="Evaluate once on the held-out test split and log access.",
    )
    args = parser.parse_args()

    splits, label_names = load_massive_locale()
    x_train, y_train = _extract_xy(splits["train"])
    x_val, y_val = _extract_xy(splits["validation"])

    search_space = [
        ("logreg", 1.0),
        ("logreg", 2.0),
        ("logreg", 5.0),
        ("linear_svc", 0.5),
        ("linear_svc", 1.0),
        ("linear_svc", 2.0),
    ]

    best_score = -1.0
    best_cfg: dict[str, Any] = {}
    best_pipeline: Pipeline | None = None
    best_val_metrics: dict[str, Any] = {}
    best_val_preds: list[int] = []
    trials: list[dict[str, Any]] = []

    for model_type, c_value in search_space:
        pipe = build_tfidf_pipeline(model_type=model_type, c_value=c_value, seed=args.seed)
        pipe.fit(x_train, y_train)
        val_preds = [int(p) for p in pipe.predict(x_val)]
        metrics = compute_classification_metrics(y_val, val_preds, label_names)
        trials.append(
            {
                "model_type": model_type,
                "C": c_value,
                "val_macro_f1": metrics["macro_f1"],
                "val_accuracy": metrics["accuracy"],
            }
        )
        if metrics["macro_f1"] > best_score:
            best_score = metrics["macro_f1"]
            best_cfg = {"model_type": model_type, "C": c_value}
            best_pipeline = pipe
            best_val_metrics = metrics
            best_val_preds = val_preds

    assert best_pipeline is not None
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, args.model_path)

    benchmark = run_cpu_benchmark(
        predict_fn=best_pipeline.predict,
        sample_texts=x_val[:64],
        artifact_path=args.model_path,
    )

    result: dict[str, Any] = {
        "system": "tfidf_linear_baseline",
        "dataset": "AmazonScience/massive (hi-IN)",
        "dataset_revision": DATASET_REVISION,
        "best_hyperparameters": best_cfg,
        "search_trials": trials,
        "validation": best_val_metrics,
        "benchmark": benchmark,
        "environment": get_environment_metadata(seed=args.seed),
    }

    if args.final:
        x_test, y_test = _extract_xy(splits["test"])
        test_preds = [int(p) for p in best_pipeline.predict(x_test)]
        result["test"] = compute_classification_metrics(y_test, test_preds, label_names)
        log_test_access(system_name="tfidf_linear_baseline", result_path=args.output)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Save validation predictions for error analysis
    preds_path = args.output.with_name("baseline_tfidf_val_preds.json")
    preds_payload = [
        {
            "id": s.sample_id,
            "text": s.text,
            "true_label": s.label,
            "pred_label": pred,
        }
        for s, pred in zip(splits["validation"], best_val_preds, strict=True)
    ]
    preds_path.write_text(json.dumps(preds_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Best: {best_cfg} | val macro-F1={best_val_metrics['macro_f1']:.4f} "
        f"| val acc={best_val_metrics['accuracy']:.4f} "
        f"| size={benchmark['model_size_mb']} MB "
        f"| p50_b1={benchmark['batches']['batch_1']['p50_ms']} ms"
    )


if __name__ == "__main__":
    main()
