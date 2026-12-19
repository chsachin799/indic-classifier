"""Gradio CPU demo for Indic Intent Classification (student_ce_int8 ONNX)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

MODEL_REPO = "chsachin/indic-distilbert-ce-int8-onnx"
MAX_LENGTH = 128

_SESSION: ort.InferenceSession | None = None
_TOKENIZER: Any = None
_ID2LABEL: dict[int, str] | None = None


def preprocess_text(text: str) -> str:
    """Normalize and validate input Hindi text."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Please enter a non-empty Hindi utterance.")
    return cleaned


def compute_top_k(
    logits: np.ndarray,
    id2label: dict[int, str],
    k: int = 3,
) -> list[tuple[str, float]]:
    """Compute softmax probabilities and return top-k (label, confidence) pairs."""
    arr = np.asarray(logits, dtype=np.float64).squeeze()
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp)
    top_indices = np.argsort(probs)[::-1][:k]
    return [(id2label[int(idx)], round(float(probs[idx]), 4)) for idx in top_indices]


def build_results_table(
    test_path: Path = Path("results/phase6_final_test.json"),
    bench_path: Path = Path("results/phase5_benchmark.json"),
) -> list[list[Any]]:
    """Load test metrics and CPU benchmark numbers from results JSON files."""
    test_data = {r["system"]: r for r in json.loads(test_path.read_text(encoding="utf-8"))}
    bench_data = {r["system"]: r for r in json.loads(bench_path.read_text(encoding="utf-8"))}
    order = ["baseline_tfidf", "teacher_fp32", "teacher_int8", "student_ce_int8", "student_kd_int8"]
    rows: list[list[Any]] = []
    for sys_name in order:
        t = test_data[sys_name]
        b = bench_data[sys_name]
        rows.append(
            [
                sys_name,
                t["macro_f1"],
                t["accuracy"],
                b["model_size_mb"],
                b["p50_b1_ms"],
            ]
        )
    return rows


def _load_model() -> tuple[ort.InferenceSession, Any, dict[int, str]]:
    global _SESSION, _TOKENIZER, _ID2LABEL
    if _SESSION is None:
        onnx_path = hf_hub_download(repo_id=MODEL_REPO, filename="model.onnx")
        cfg_path = hf_hub_download(repo_id=MODEL_REPO, filename="config.json")
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        _ID2LABEL = {int(k): v for k, v in cfg["id2label"].items()}
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_REPO)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        _SESSION = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    return _SESSION, _TOKENIZER, _ID2LABEL  # type: ignore[return-value]


def predict_intent(text: str) -> tuple[dict[str, float], str]:
    """Run CPU ONNX inference and return top-3 intents + latency string."""
    cleaned = preprocess_text(text)
    session, tokenizer, id2label = _load_model()
    t0 = time.perf_counter()
    enc = tokenizer(
        [cleaned],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="np",
    )
    input_names = {inp.name for inp in session.get_inputs()}
    feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in input_names}
    logits = session.run(["logits"], feeds)[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    top3 = compute_top_k(logits, id2label, k=3)
    return {label: conf for label, conf in top3}, f"{latency_ms:.2f} ms"


def create_demo():
    """Build the Gradio Blocks interface."""
    import gradio as gr

    table_rows = build_results_table()
    with gr.Blocks(title="Indic Intent Classifier (hi-IN)") as demo:
        gr.Markdown("# Indic Intent Classifier (`hi-IN`, ONNX INT8)")
        gr.Markdown(
            "Enter a Hindi utterance to classify its intent using `student_ce_int8` "
            "(DistilBERT-multilingual ONNX INT8 on CPU)."
        )
        with gr.Row():
            inp = gr.Textbox(
                label="Hindi Utterance",
                placeholder="लाइट्स को बंद कर दो",
            )
        btn = gr.Button("Classify")
        with gr.Row():
            out_labels = gr.Label(label="Top-3 Intents", num_top_classes=3)
            out_latency = gr.Textbox(label="Request Latency (CPU)")

        gr.Examples(
            examples=[
                ["लाइट्स को बंद कर दो"],
                ["कल सुबह सात बजे का अलार्म लगाओ"],
                ["आज दिल्ली का मौसम कैसा है"],
            ],
            inputs=inp,
        )

        gr.Markdown("### Benchmark Comparison (Test Split `n=2,974` & Laptop CPU)")
        gr.Dataframe(
            value=table_rows,
            headers=["System", "Test Macro-F1", "Test Accuracy", "Size (MB)", "p50 Latency (ms)"],
            interactive=False,
        )
        gr.Markdown(
            "*Note: Translated dataset (`AmazonScience/massive` `hi-IN`, CC-BY-4.0), 60 intents; "
            "benchmark latency is from the author's laptop CPU.*"
        )
        btn.click(fn=predict_intent, inputs=inp, outputs=[out_labels, out_latency])
    return demo


if __name__ == "__main__":
    create_demo().launch()
