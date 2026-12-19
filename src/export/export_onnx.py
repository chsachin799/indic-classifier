"""Export private HF teacher and student models to ONNX fp32 and INT8."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS = {
    "teacher": "chsachin/indic-muril-base-lr1e-4",
    "student_kd": "chsachin/indic-distilbert-kd",
    "student_ce": "chsachin/indic-distilbert-ce",
}

MAX_LENGTH = 128
OPSET_VERSION = 17


def export_model(name: str, repo_id: str, hf_token: str, out_root: Path) -> None:
    """Download a HF model, export to ONNX fp32, and quantize to INT8."""
    fp32_dir = out_root / f"{name}_fp32"
    int8_dir = out_root / f"{name}_int8"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    int8_dir.mkdir(parents=True, exist_ok=True)

    fp32_onnx = fp32_dir / "model.onnx"
    int8_onnx = int8_dir / "model.onnx"

    print(f"[{name}] Loading {repo_id}...")
    tokenizer = AutoTokenizer.from_pretrained(repo_id, token=hf_token)
    model = AutoModelForSequenceClassification.from_pretrained(repo_id, token=hf_token)
    model.eval()

    tokenizer.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(int8_dir)

    dummy = tokenizer(
        "नमस्ते दुनिया",
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    input_names = ["input_ids", "attention_mask"]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"},
    }

    print(f"[{name}] Exporting fp32 ONNX -> {fp32_onnx}")
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_onnx),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=OPSET_VERSION,
            do_constant_folding=True,
        )

    print(f"[{name}] Quantizing INT8 -> {int8_onnx}")
    quantize_dynamic(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        weight_type=QuantType.QInt8,
    )
    print(f"[{name}] Done.")


def main() -> None:
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN not found in environment or .env")

    out_root = Path("models")
    for name, repo_id in MODELS.items():
        export_model(name, repo_id, hf_token, out_root)


if __name__ == "__main__":
    main()
