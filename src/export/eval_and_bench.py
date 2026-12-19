"""Evaluate ONNX fp32/INT8 models on validation, check PyTorch agreement, and run CPU benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from src.bench.cpu_benchmark import run_cpu_benchmark
from src.data.load import load_massive_locale
from src.eval.metrics import compute_classification_metrics
from transformers import AutoTokenizer

MAX_LENGTH = 128
NUM_THREADS = 4

ONNX_MODELS = [
    ("teacher_fp32", Path("models/teacher_fp32"), Path("results/kaggle_outputs/muril_1e-4/val_preds.json")),
    ("teacher_int8", Path("models/teacher_int8"), None),
    ("student_kd_fp32", Path("models/student_kd_fp32"), Path("results/kaggle_outputs/student_kd/val_preds.json")),
    ("student_kd_int8", Path("models/student_kd_int8"), None),
    ("student_ce_fp32", Path("models/student_ce_fp32"), Path("results/kaggle_outputs/student_ce/val_preds.json")),
    ("student_ce_int8", Path("models/student_ce_int8"), None),
]


def make_onnx_predict_fn(model_dir: Path, num_threads: int = NUM_THREADS):
    """Create a predict_fn(texts) that includes tokenization + ONNX Runtime inference."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(model_dir / "model.onnx"),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_names = {inp.name for inp in session.get_inputs()}

    def predict_fn(texts: list[str]) -> np.ndarray:
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="np",
        )
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in input_names}
        logits = session.run(["logits"], feeds)[0]
        return np.argmax(logits, axis=-1)

    return predict_fn


def eval_on_val(
    predict_fn,
    texts: list[str],
    y_true: list[int],
    label_names: list[str],
    batch_size: int = 32,
) -> tuple[dict[str, Any], list[int]]:
    """Run batched validation inference and compute metrics."""
    preds: list[int] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        preds.extend(predict_fn(batch).tolist())
    metrics = compute_classification_metrics(y_true, preds, label_names)
    return metrics, preds


def plot_pareto(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Plot Macro-F1 vs p50 batch-1 latency (ms), bubble size = model size (MB)."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for r in rows:
        size_mb = r["model_size_mb"]
        ax.scatter(
            r["p50_b1_ms"],
            r["macro_f1"],
            s=max(size_mb * 2.0, 40.0),
            alpha=0.7,
            edgecolors="black",
            linewidth=1.0,
        )
        ax.annotate(
            f"{r['system']}\n({size_mb:.1f} MB)",
            (r["p50_b1_ms"], r["macro_f1"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )

    ax.set_xlabel("CPU p50 Latency, Batch=1 (ms) [lower is better]")
    ax.set_ylabel("Validation Macro-F1 [higher is better]")
    ax.set_title("Indic Intent Classifier: Validation Macro-F1 vs CPU Latency (Bubble = Size MB)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    splits, label_names = load_massive_locale(locale="hi-IN")
    val_samples = splits["validation"]
    val_texts: list[str] = [s.text for s in val_samples]
    y_true: list[int] = [s.label for s in val_samples]

    results: list[dict[str, Any]] = []

    # 1. TF-IDF baseline
    tfidf_path = Path("models/baseline_tfidf.joblib")
    tfidf_model = joblib.load(tfidf_path)
    tfidf_metrics, _ = eval_on_val(tfidf_model.predict, val_texts, y_true, label_names)
    tfidf_bench = run_cpu_benchmark(
        predict_fn=tfidf_model.predict,
        sample_texts=val_texts[:200],
        artifact_path=tfidf_path,
        num_threads=NUM_THREADS,
    )
    results.append(
        {
            "system": "baseline_tfidf",
            "macro_f1": round(tfidf_metrics["macro_f1"], 4),
            "accuracy": round(tfidf_metrics["accuracy"], 4),
            "pt_agreement": None,
            "model_size_mb": round(tfidf_bench["model_size_mb"], 2),
            "p50_b1_ms": round(tfidf_bench["batches"]["batch_1"]["p50_ms"], 2),
            "p95_b1_ms": round(tfidf_bench["batches"]["batch_1"]["p95_ms"], 2),
            "p50_b32_ms": round(tfidf_bench["batches"]["batch_32"]["p50_ms"], 2),
            "p95_b32_ms": round(tfidf_bench["batches"]["batch_32"]["p95_ms"], 2),
            "peak_rss_mb": tfidf_bench["peak_rss_mb"],
            "hardware": tfidf_bench["hardware"],
            "protocol": tfidf_bench["protocol"],
        }
    )

    # 2. ONNX fp32 and INT8 models
    for name, model_dir, pt_preds_path in ONNX_MODELS:
        print(f"Evaluating & benchmarking {name}...")
        predict_fn = make_onnx_predict_fn(model_dir, num_threads=NUM_THREADS)
        metrics, preds = eval_on_val(predict_fn, val_texts, y_true, label_names)

        agreement: float | None = None
        if pt_preds_path is not None and pt_preds_path.exists():
            pt_data = json.loads(pt_preds_path.read_text(encoding="utf-8"))
            pt_preds = [x["pred_label"] for x in pt_data] if isinstance(pt_data, list) else pt_data["y_pred"]
            agreement = round(float(np.mean(np.array(preds) == np.array(pt_preds))), 4)

        bench = run_cpu_benchmark(
            predict_fn=predict_fn,
            sample_texts=val_texts[:200],
            artifact_path=model_dir,
            num_threads=NUM_THREADS,
        )
        results.append(
            {
                "system": name,
                "macro_f1": round(metrics["macro_f1"], 4),
                "accuracy": round(metrics["accuracy"], 4),
                "pt_agreement": agreement,
                "model_size_mb": round(bench["model_size_mb"], 2),
                "p50_b1_ms": round(bench["batches"]["batch_1"]["p50_ms"], 2),
                "p95_b1_ms": round(bench["batches"]["batch_1"]["p95_ms"], 2),
                "p50_b32_ms": round(bench["batches"]["batch_32"]["p50_ms"], 2),
                "p95_b32_ms": round(bench["batches"]["batch_32"]["p95_ms"], 2),
                "peak_rss_mb": bench["peak_rss_mb"],
                "hardware": bench["hardware"],
                "protocol": bench["protocol"],
            }
        )

    out_json = Path("results/phase5_benchmark.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    plot_pareto(results, Path("results/pareto_macro_f1_vs_p50.png"))

    print("\n=== Phase 5 Results ===")
    for r in results:
        print(
            f"{r['system']:16s} | F1={r['macro_f1']:.4f} | Acc={r['accuracy']:.4f} | "
            f"Agree={r['pt_agreement']} | Size={r['model_size_mb']:7.2f} MB | "
            f"p50(b1)={r['p50_b1_ms']:6.2f} ms | p95(b1)={r['p95_b1_ms']:6.2f} ms | "
            f"RSS={r['peak_rss_mb']:.1f} MB"
        )


if __name__ == "__main__":
    main()
