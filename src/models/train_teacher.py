"""Fine-tune a multilingual transformer teacher on MASSIVE (hi-IN) on Kaggle/Colab GPU."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.data.load import DATASET_REVISION, TextSample, load_massive_locale
from src.eval.metrics import compute_classification_metrics, get_environment_metadata


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for teacher fine-tuning."""
    parser = argparse.ArgumentParser(description="Fine-tune a multilingual teacher model.")
    parser.add_argument("--backbone", type=str, default="google/muril-base-cased")
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/teacher"))
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default="",
        help="Optional HF Hub repo id to push best checkpoint (uses HF_TOKEN env var).",
    )
    return parser.parse_args(argv)


def compute_class_support(samples: list[TextSample], label_names: list[str]) -> dict[str, int]:
    """Count validation/train support per class name."""
    counts = Counter(s.label for s in samples)
    return {label_names[i]: int(counts.get(i, 0)) for i in range(len(label_names))}


def save_teacher_artifacts(
    output_dir: Path,
    metrics_payload: dict[str, Any],
    val_preds_payload: list[dict[str, Any]],
) -> None:
    """Save metrics JSON and validation predictions JSON to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    (output_dir / "val_preds.json").write_text(
        json.dumps(val_preds_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def train_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Run mixed-precision fine-tuning with early stopping on validation macro-F1."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    splits, label_names = load_massive_locale()
    train_samples = splits["train"]
    val_samples = splits["validation"]

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.backbone, num_labels=len(label_names)
    ).to(device)

    class IntentDataset(Dataset):
        def __init__(self, samples: list[TextSample]) -> None:
            self.encodings = tokenizer(
                [s.text for s in samples],
                truncation=True,
                padding="max_length",
                max_length=args.max_len,
                return_tensors="pt",
            )
            self.labels = torch.tensor([s.label for s in samples], dtype=torch.long)

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "input_ids": self.encodings["input_ids"][idx],
                "attention_mask": self.encodings["attention_mask"][idx],
                "labels": self.labels[idx],
            }

    train_loader = DataLoader(
        IntentDataset(train_samples), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        IntentDataset(val_samples), batch_size=args.batch_size, shuffle=False
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    best_val_metrics: dict[str, Any] = {}
    best_val_preds: list[int] = []
    history: list[dict[str, float]] = []
    ckpt_dir = args.output_dir / "best_checkpoint"

    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item())

        avg_train_loss = total_loss / max(len(train_loader), 1)

        model.eval()
        val_preds: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                val_preds.extend(logits.argmax(dim=-1).cpu().tolist())

        y_val = [s.label for s in val_samples]
        val_metrics = compute_classification_metrics(y_val, val_preds, label_names)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_macro_f1": round(val_metrics["macro_f1"], 4),
                "val_accuracy": round(val_metrics["accuracy"], 4),
            }
        )
        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={avg_train_loss:.4f} "
            f"| val_macro_f1={val_metrics['macro_f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_val_preds = val_preds
            epochs_without_improvement = 0
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)

            hf_token = os.environ.get("HF_TOKEN", "").strip()
            if args.hf_repo_id and hf_token:
                model.push_to_hub(args.hf_repo_id, token=hf_token, private=True)
                tokenizer.push_to_hub(args.hf_repo_id, token=hf_token, private=True)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    elapsed_s = round(time.perf_counter() - t_start, 2)
    best_val_metrics["per_class_support"] = compute_class_support(val_samples, label_names)

    metrics_payload = {
        "system": f"teacher_{args.backbone.replace('/', '_')}",
        "dataset": "AmazonScience/massive (hi-IN)",
        "dataset_revision": DATASET_REVISION,
        "config": {
            "backbone": args.backbone,
            "lr": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "max_len": args.max_len,
            "patience": args.patience,
            "fp16": use_amp,
        },
        "best_epoch": best_epoch,
        "training_time_sec": elapsed_s,
        "history": history,
        "validation": best_val_metrics,
        "environment": get_environment_metadata(seed=args.seed),
    }
    val_preds_payload = [
        {
            "id": s.sample_id,
            "text": s.text,
            "true_label": s.label,
            "pred_label": pred,
        }
        for s, pred in zip(val_samples, best_val_preds, strict=True)
    ]
    save_teacher_artifacts(args.output_dir, metrics_payload, val_preds_payload)
    return metrics_payload


def main() -> None:
    args = parse_args()
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
