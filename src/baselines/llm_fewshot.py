"""Few-shot LLM baseline on a fixed stratified validation subset (free tier)."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from src.data.load import load_massive_locale
from src.eval.metrics import compute_classification_metrics

DEFAULT_MODEL = "gemini-3.5-flash-lite"
SUBSET_IDS_PATH = Path("results/val_subset_300_ids.json")
CACHE_DIR = Path("results/llm_cache")
TFIDF_PREDS_PATH = Path("results/baseline_tfidf_val_preds.json")
MURIL_PREDS_PATH = Path("results/kaggle_outputs/muril_1e-4/val_preds.json")
OUTPUT_METRICS_PATH = Path("results/llm_fewshot_gemini.json")
OUTPUT_PREDS_PATH = Path("results/llm_fewshot_gemini_val_preds.json")


def load_env_key(env_path: Path = Path(".env"), key_name: str = "GEMINI_API_KEY") -> str:
    """Read an API key from .env or environment without printing it."""
    val = os.environ.get(key_name, "").strip()
    if val:
        return val
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                return v.strip().strip('"').strip("'")
    raise RuntimeError(f"{key_name} not found in environment or {env_path}")


def build_or_load_stratified_subset(
    val_samples: list,
    target_size: int = 300,
    seed: int = 42,
    ids_path: Path = SUBSET_IDS_PATH,
) -> list:
    """Create or load a fixed stratified validation subset (~300 samples)."""
    by_id = {s.sample_id: s for s in val_samples}
    if ids_path.exists():
        saved_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        return [by_id[i] for i in saved_ids if i in by_id]

    rng = random.Random(seed)
    by_label: dict[str, list] = {}
    for s in val_samples:
        by_label.setdefault(s.label, []).append(s)

    selected = []
    total = len(val_samples)
    for label in sorted(by_label):
        group = list(by_label[label])
        rng.shuffle(group)
        k = max(1, round(len(group) * target_size / total))
        selected.extend(group[:k])

    rng.shuffle(selected)
    if len(selected) > target_size:
        selected = selected[:target_size]

    ids_path.parent.mkdir(parents=True, exist_ok=True)
    ids_path.write_text(json.dumps([s.sample_id for s in selected], indent=2), encoding="utf-8")
    return selected


def select_fewshot_examples(train_samples: list, n_examples: int = 15, seed: int = 42) -> list:
    """Pick diverse few-shot examples from the train split only."""
    rng = random.Random(seed)
    by_label: dict[str, list] = {}
    for s in train_samples:
        by_label.setdefault(s.label, []).append(s)

    labels = sorted(by_label)
    rng.shuffle(labels)
    chosen = []
    for label in labels[:n_examples]:
        chosen.append(rng.choice(by_label[label]))
    return chosen


def build_prompt(labels: list[str], fewshot: list, batch: list) -> str:
    """Build a compact 60-label few-shot classification prompt for a batch."""
    label_str = ", ".join(labels)
    lines = [
        "Classify each Hindi utterance into exactly one intent label from this list:",
        label_str,
        "",
        "Examples:",
    ]
    for ex in fewshot:
        lines.append(f'- "{ex.text}" -> {ex.label}')
    lines.extend([
        "",
        "Classify the following utterances. Return ONLY a JSON array of objects "
        'with keys "id" and "label", in the same order.',
        "Utterances:",
    ])
    for s in batch:
        lines.append(json.dumps({"id": s.sample_id, "text": s.text}, ensure_ascii=False))
    return "\n".join(lines)


def call_gemini_with_backoff(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    max_retries: int = 5,
) -> tuple[dict, float]:
    """Call Gemini generateContent with exponential backoff on HTTP 429/5xx."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }).encode("utf-8")

    delay = 5.0
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                latency = time.perf_counter() - t0
                return json.loads(resp.read().decode("utf-8")), latency
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError("Exceeded max retries calling Gemini API")


def parse_batch_response(raw_resp: dict, valid_labels: set[str]) -> tuple[dict[str, str], int]:
    """Extract {id: label} from Gemini response and count invalid labels."""
    text = raw_resp["candidates"][0]["content"]["parts"][0]["text"]
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    items = json.loads(match.group(0) if match else text)
    preds: dict[str, str] = {}
    invalid = 0
    for item in items:
        sid = str(item.get("id", ""))
        lbl = str(item.get("label", "")).strip()
        if lbl not in valid_labels:
            invalid += 1
            lbl = "INVALID_LABEL"
        preds[sid] = lbl
    return preds, invalid


def score_preds_on_subset(
    preds_path: Path,
    subset_ids: list[str],
    labels: list[str],
) -> dict:
    """Score saved predictions on the exact same validation subset IDs."""
    rows = json.loads(preds_path.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows}
    y_true = [by_id[i]["true_label"] for i in subset_ids]
    y_pred = [by_id[i]["pred_label"] for i in subset_ids]
    return compute_classification_metrics(y_true, y_pred, labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cached LLM few-shot baseline.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--subset-size", type=int, default=300)
    parser.add_argument("--sleep-sec", type=float, default=6.5)
    args = parser.parse_args()

    api_key = load_env_key()
    splits, labels = load_massive_locale()
    val_subset = build_or_load_stratified_subset(splits["validation"], target_size=args.subset_size)
    fewshot = select_fewshot_examples(splits["train"], n_examples=15, seed=42)
    valid_labels = set(labels)

    batches = [
        val_subset[i : i + args.batch_size]
        for i in range(0, len(val_subset), args.batch_size)
    ]
    sample_prompt = build_prompt(labels, fewshot, batches[0])
    est_input_tokens = int(len(sample_prompt) / 3.5) * len(batches)
    print(
        f"Estimate: {len(val_subset)} samples, {len(batches)} requests, "
        f"~{est_input_tokens} input tokens (model={args.model})."
    )

    cache_subdir = CACHE_DIR / args.model.replace("/", "_")
    cache_subdir.mkdir(parents=True, exist_ok=True)

    all_preds: dict[str, str] = {}
    total_latency = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    total_invalid = 0

    for idx, batch in enumerate(batches):
        cache_file = cache_subdir / f"batch_{idx:03d}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            raw_resp = cached["response"]
            latency = cached["latency_sec"]
        else:
            prompt = build_prompt(labels, fewshot, batch)
            raw_resp, latency = call_gemini_with_backoff(prompt, api_key, model=args.model)
            cache_file.write_text(
                json.dumps({"response": raw_resp, "latency_sec": latency}, ensure_ascii=False),
                encoding="utf-8",
            )
            if idx < len(batches) - 1:
                time.sleep(args.sleep_sec)

        usage = raw_resp.get("usageMetadata", {})
        total_input_tokens += int(usage.get("promptTokenCount", 0))
        total_output_tokens += int(usage.get("candidatesTokenCount", 0))
        total_latency += latency
        batch_preds, invalid = parse_batch_response(raw_resp, valid_labels)
        total_invalid += invalid
        all_preds.update(batch_preds)

    label_to_id = {name: i for i, name in enumerate(labels)}
    subset_ids = [s.sample_id for s in val_subset]
    y_true = [s.label for s in val_subset]
    y_pred_str = [all_preds.get(s.sample_id, "INVALID_LABEL") for s in val_subset]
    y_pred = [label_to_id.get(p, -1) for p in y_pred_str]
    invalid_count = sum(1 for p in y_pred if p == -1)

    llm_metrics = compute_classification_metrics(y_true, y_pred, labels)
    tfidf_metrics = score_preds_on_subset(TFIDF_PREDS_PATH, subset_ids, labels)
    muril_metrics = score_preds_on_subset(MURIL_PREDS_PATH, subset_ids, labels)

    pred_rows = [
        {"id": s.sample_id, "text": s.text, "true_label": s.label, "pred_label": p}
        for s, p in zip(val_subset, y_pred, strict=True)
    ]
    OUTPUT_PREDS_PATH.write_text(json.dumps(pred_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "model": args.model,
        "date_utc": datetime.now(UTC).isoformat(),
        "subset_size": len(val_subset),
        "num_requests": len(batches),
        "total_latency_sec": round(total_latency, 2),
        "avg_latency_per_request_sec": round(total_latency / len(batches), 2),
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "invalid_label_count": invalid_count,
        "invalid_label_rate": round(invalid_count / len(val_subset), 4),
        "llm_fewshot": {
            "accuracy": llm_metrics["accuracy"],
            "macro_f1": llm_metrics["macro_f1"],
        },
        "tfidf_on_subset": {
            "accuracy": tfidf_metrics["accuracy"],
            "macro_f1": tfidf_metrics["macro_f1"],
        },
        "muril_teacher_on_subset": {
            "accuracy": muril_metrics["accuracy"],
            "macro_f1": muril_metrics["macro_f1"],
        },
    }
    OUTPUT_METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
