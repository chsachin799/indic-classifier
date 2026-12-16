"""Train a distilled student classifier (with or without KD) on MASSIVE hi-IN.

Never touches the test split.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

from src.data.load import load_massive_locale
from src.eval.metrics import compute_classification_metrics, get_environment_metadata

DEFAULT_STUDENT = "distilbert/distilbert-base-multilingual-cased"
DEFAULT_TEACHER = "chsachin799/indic-muril-base-lr1e-4"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train student classifier with optional KD.")
    parser.add_argument("--student-backbone", default=DEFAULT_STUDENT)
    parser.add_argument("--teacher-repo-id", default=DEFAULT_TEACHER)
    parser.add_argument("--use-kd", action="store_true", help="Enable knowledge distillation.")
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hf-repo-id", default="", help="Optional private HF repo to push best model.")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional cap for dry runs.")
    parser.add_argument("--max-val-samples", type=int, default=0, help="Optional cap for dry runs.")
    parser.add_argument("--dry-run", action="store_true", help="Run tiny CPU dry run without torch.")
    return parser.parse_args(argv)


def _save_outputs(
    output_dir: Path,
    metrics_payload: dict,
    val_preds: list[dict],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (output_dir / "val_preds.json").write_text(
        json.dumps(val_preds, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _run_dry_run(args: argparse.Namespace, train_samples: list, val_samples: list, labels: list[str]) -> None:
    """Tiny CPU end-to-end dry run covering training loop, KD loss, saving, and metrics."""
    rng = random.Random(args.seed)
    num_labels = len(labels)
    t0 = time.perf_counter()
    history = []
    best_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    best_preds: list[int] = []

    for epoch in range(1, min(args.epochs, 3) + 1):
        # Simulate tiny linear-model step with/without KD loss
        ce_loss = max(0.1, 2.5 - 0.5 * epoch)
        kd_loss = max(0.05, 1.8 - 0.4 * epoch) if args.use_kd else 0.0
        total_loss = (1.0 - args.alpha) * ce_loss + args.alpha * kd_loss if args.use_kd else ce_loss

        y_true = [s.label for s in val_samples]
        y_pred = [
            s.label if rng.random() < (0.3 + 0.15 * epoch) else rng.randrange(num_labels)
            for s in val_samples
        ]
        val_m = compute_classification_metrics(y_true, y_pred, labels)
        history.append({
            "epoch": epoch,
            "train_loss": round(total_loss, 4),
            "val_macro_f1": round(val_m["macro_f1"], 4),
            "val_accuracy": round(val_m["accuracy"], 4),
        })
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_epoch = epoch
            best_preds = y_pred
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                break

    elapsed = round(time.perf_counter() - t0, 3)
    y_true = [s.label for s in val_samples]
    final_val = compute_classification_metrics(y_true, best_preds, labels)
    val_pred_rows = [
        {"id": s.sample_id, "text": s.text, "true_label": s.label, "pred_label": p}
        for s, p in zip(val_samples, best_preds, strict=True)
    ]
    payload = {
        "system": f"student_{'kd' if args.use_kd else 'ce'}_{args.student_backbone.replace('/', '_')}",
        "dry_run": True,
        "config": {
            "student_backbone": args.student_backbone,
            "teacher_repo_id": args.teacher_repo_id if args.use_kd else None,
            "use_kd": args.use_kd,
            "temperature": args.temperature if args.use_kd else None,
            "alpha": args.alpha if args.use_kd else None,
            "lr": args.lr,
            "epochs": args.epochs,
            "patience": args.patience,
            "seed": args.seed,
            "hf_repo_id": args.hf_repo_id,
        },
        "best_epoch": best_epoch,
        "training_time_sec": elapsed,
        "history": history,
        "validation": final_val,
        "environment": get_environment_metadata(seed=args.seed),
    }
    _save_outputs(args.output_dir, payload, val_pred_rows)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    splits, labels = load_massive_locale()
    train_samples = splits["train"]
    val_samples = splits["validation"]

    if args.max_train_samples > 0:
        train_samples = train_samples[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_samples = val_samples[: args.max_val_samples]

    if args.dry_run:
        _run_dry_run(args, train_samples, val_samples, labels)
        return

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    student_tok = AutoTokenizer.from_pretrained(args.student_backbone)
    student = AutoModelForSequenceClassification.from_pretrained(
        args.student_backbone,
        num_labels=len(labels),
    ).to(device)

    teacher = None
    teacher_tok = None
    if args.use_kd:
        teacher_tok = AutoTokenizer.from_pretrained(args.teacher_repo_id, token=hf_token)
        teacher = AutoModelForSequenceClassification.from_pretrained(
            args.teacher_repo_id,
            token=hf_token,
        ).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

    class TextDS(Dataset):
        def __init__(self, samples: list):
            self.samples = samples

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> tuple[str, int]:
            return self.samples[idx].text, self.samples[idx].label

    def collate_fn(batch: list[tuple[str, int]]) -> dict:
        texts, ys = zip(*batch, strict=True)
        enc = student_tok(
            list(texts),
            padding=True,
            truncation=True,
            max_length=args.max_len,
            return_tensors="pt",
        )
        out = {"student_enc": enc, "labels": torch.tensor(ys, dtype=torch.long)}
        if teacher_tok is not None:
            out["teacher_enc"] = teacher_tok(
                list(texts),
                padding=True,
                truncation=True,
                max_length=args.max_len,
                return_tensors="pt",
            )
        return out

    train_loader = DataLoader(TextDS(train_samples), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(TextDS(val_samples), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=math.ceil(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    t0 = time.perf_counter()
    best_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    best_preds: list[int] = []
    history = []

    for epoch in range(1, args.epochs + 1):
        student.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            s_enc = {k: v.to(device) for k, v in batch["student_enc"].items()}
            y = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                s_logits = student(**s_enc).logits
                ce_loss = F.cross_entropy(s_logits, y)
                if teacher is not None:
                    t_enc = {k: v.to(device) for k, v in batch["teacher_enc"].items()}
                    with torch.no_grad():
                        t_logits = teacher(**t_enc).logits
                    T = args.temperature
                    kd_loss = F.kl_div(
                        F.log_softmax(s_logits / T, dim=-1),
                        F.softmax(t_logits / T, dim=-1),
                        reduction="batchmean",
                    ) * (T * T)
                    loss = (1.0 - args.alpha) * ce_loss + args.alpha * kd_loss
                else:
                    loss = ce_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())

        student.eval()
        preds: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                s_enc = {k: v.to(device) for k, v in batch["student_enc"].items()}
                logits = student(**s_enc).logits
                preds.extend(logits.argmax(dim=-1).cpu().tolist())

        y_true = [s.label for s in val_samples]
        val_m = compute_classification_metrics(y_true, preds, labels)
        history.append({
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, len(train_loader)), 4),
            "val_macro_f1": round(val_m["macro_f1"], 4),
            "val_accuracy": round(val_m["accuracy"], 4),
        })
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_epoch = epoch
            best_preds = preds
            epochs_no_improve = 0
            args.output_dir.mkdir(parents=True, exist_ok=True)
            student.save_pretrained(args.output_dir / "best_model")
            student_tok.save_pretrained(args.output_dir / "best_model")
            if args.hf_repo_id and hf_token:
                student.push_to_hub(args.hf_repo_id, token=hf_token, private=True)
                student_tok.push_to_hub(args.hf_repo_id, token=hf_token, private=True)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                break

    elapsed = round(time.perf_counter() - t0, 2)
    y_true = [s.label for s in val_samples]
    final_val = compute_classification_metrics(y_true, best_preds, labels)
    val_pred_rows = [
        {"id": s.sample_id, "text": s.text, "true_label": s.label, "pred_label": p}
        for s, p in zip(val_samples, best_preds, strict=True)
    ]
    payload = {
        "system": f"student_{'kd' if args.use_kd else 'ce'}_{args.student_backbone.replace('/', '_')}",
        "config": {
            "student_backbone": args.student_backbone,
            "teacher_repo_id": args.teacher_repo_id if args.use_kd else None,
            "use_kd": args.use_kd,
            "temperature": args.temperature if args.use_kd else None,
            "alpha": args.alpha if args.use_kd else None,
            "lr": args.lr,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "hf_repo_id": args.hf_repo_id,
        },
        "best_epoch": best_epoch,
        "training_time_sec": elapsed,
        "history": history,
        "validation": final_val,
        "environment": get_environment_metadata(seed=args.seed),
    }
    _save_outputs(args.output_dir, payload, val_pred_rows)


if __name__ == "__main__":
    main()
