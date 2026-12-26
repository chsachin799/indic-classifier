# Indic Intent Classification: Distillation & CPU Deployment (`hi-IN`)

- **Public ONNX INT8 Model:** [chsachin/indic-distilbert-ce-int8-onnx](https://huggingface.co/chsachin/indic-distilbert-ce-int8-onnx)
- **Live Browser Demo (Static HF Space, ONNX Runtime Web):** [chsachin/indic-intent-classifier](https://huggingface.co/spaces/chsachin/indic-intent-classifier) (downloads ~133 MB on first load; WebAssembly latency is not comparable to the native CPU benchmark table)
- **Local Gradio Demo** (loads the public ONNX INT8 model on CPU):
  ```powershell
  python -m venv .venv-app
  .venv-app\Scripts\pip install -r app/requirements.txt
  .venv-app\Scripts\python -m app.app
  ```

A reproducible benchmark comparing a TF-IDF + LinearSVC baseline, a 15-shot LLM baseline, a fine-tuned MuRIL teacher, and DistilBERT-multilingual students (CE vs. Knowledge Distillation) exported to ONNX fp32 and INT8 for CPU inference.

## Problem & Dataset

- **Task:** 60-class intent classification on Hindi (`hi-IN`) utterances.
- **Dataset:** `AmazonScience/massive` (`hi-IN`, `refs/convert/parquet` revision `ed58ac423a2f4121720918bf5301577edce4ffd3`), translated from English, licensed under **CC-BY-4.0**.
- **Splits:** `train` (`11,514`), `validation` (`2,033`), `test` (`2,974`, locked until final `--final` evaluation).

## Validation & CPU Benchmark Results (Phase 5)

Evaluated on `validation` (`n=2,033`) with `num_threads=4`, `warmup_runs=20`, `timed_runs=200`, `batch_sizes=(1, 32)` (tokenization included in latency) on `Intel64 Family 6 Model 140 Stepping 1` (2 physical / 4 logical cores, `7.8 GB` RAM).

| System | Val Macro-F1 | Val Acc | PT Agreement | Size (MB) | p50 b1 (ms) | p95 b1 (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_tfidf` | 0.8059 | 0.8288 | — | 11.33 | 1.38 | 2.77 | 419.6 |
| `teacher_fp32` | 0.8357 | 0.8534 | 1.0000 | 913.90 | 19.00 | 38.61 | 879.7 |
| `teacher_int8` | 0.8230 | 0.8416 | — | 669.34 | 12.13 | 29.10 | 894.5 |
| `student_kd_fp32` | 0.7902 | 0.8396 | 1.0000 | 519.91 | 9.99 | 15.20 | 554.3 |
| `student_kd_int8` | 0.7654 | 0.8323 | — | 132.72 | 6.19 | 15.92 | 529.8 |
| `student_ce_fp32` | 0.7849 | 0.8318 | 1.0000 | 519.91 | 13.00 | 24.16 | 559.2 |
| `student_ce_int8` | 0.7706 | 0.8219 | — | 132.72 | 4.40 | 14.29 | 522.9 |

![Validation Macro-F1 vs CPU p50 Latency](results/pareto_macro_f1_vs_p50.png)

- **15-shot LLM baseline (`gemini-3.5-flash-lite`):** Evaluated on a 300-sample stratified validation subset (`0.7918` macro-F1 / `0.8067` accuracy vs. `0.7992` macro-F1 for TF-IDF and `0.8140` for the MuRIL teacher on the same subset); not evaluated on the full validation split or the test set.

## Final Test Results (Phase 6, `--final`)

Evaluated once on `test` (`n=2,974`) with 1,000-resample bootstrap 95% confidence intervals (`seed=42`), logged to `results/test_access_log.jsonl`.

| System | Test Macro-F1 [95% CI] | Test Accuracy [95% CI] |
|---|---|---|
| `baseline_tfidf` | 0.7580 [0.7269, 0.7757] | 0.8070 [0.7932, 0.8211] |
| `teacher_fp32` | **0.7891** [0.7666, 0.8043] | **0.8554** [0.8423, 0.8689] |
| `teacher_int8` | 0.7717 [0.7447, 0.7871] | 0.8403 [0.8268, 0.8544] |
| `student_kd_int8` | 0.7624 [0.7333, 0.7799] | 0.8204 [0.8070, 0.8346] |
| `student_ce_int8` | 0.7750 [0.7403, 0.7942] | 0.8174 [0.8033, 0.8315] |

## Honest Conclusion

- **TF-IDF is a strong baseline here:** At `11.33 MB` and `1.38 ms` p50 batch-1 CPU latency, `baseline_tfidf` achieves `0.7580` test macro-F1 (`0.8070` accuracy). `teacher_fp32` test accuracy (`0.8554`, 95% CI `0.8423–0.8689`) is above `baseline_tfidf` (`0.8070`, 95% CI `0.7932–0.8211`) with non-overlapping CIs, while their macro-F1 CIs overlap (`[0.7666, 0.8043]` vs. `[0.7269, 0.7757]`).
- **Student INT8 vs. TF-IDF:** Differences between `student_kd_int8` (`0.7624`), `student_ce_int8` (`0.7750`), and `baseline_tfidf` (`0.7580`) are within the 95% CIs, so no student-beats-TF-IDF claim is made.
- **Validation-to-test drop:** All systems dropped by roughly `0.05` macro-F1 from validation to test (`baseline_tfidf`: `-0.0479`, `teacher_fp32`: `-0.0466`, `teacher_int8`: `-0.0513`).
- **KD gap is within noise:** On validation (single seed `42`), `student_kd` (`0.7902`) edged out `student_ce` (`0.7849`) by `+0.0053`, but on the final test split `student_ce_int8` (`0.7750`) scored higher than `student_kd_int8` (`0.7624`) with overlapping 95% CIs. We do not claim KD improves over CE here.

## Error Analysis

- **TF-IDF vs. MuRIL (Validation, `n=2,033`):** `both_right=1610`, `both_wrong=223`, `muril_fixed=125`, `muril_broke=75` (`+50` net).
- **Hardest classes:** Broad/catch-all intents such as `general_quirky` overlap heavily with `qa_factoid` and `news_query`; low-support classes (`cooking_query`, `audio_volume_other`) show high variance.

## Limitations

- **Single seed (`42`):** Teacher selection and student CE/KD runs used a single random seed.
- **300-sample LLM subset:** `gemini-3.5-flash-lite` (15-shot) was evaluated on a 300-sample stratified validation subset (`0.7918` macro-F1 / `0.8067` accuracy), not the full split.
- **Translated dataset:** MASSIVE `hi-IN` is translated from English, which may not reflect natural Hindi phrasing.
- **CPU benchmark noise (~30%):** Identical student architectures (`student_kd_fp32` at `9.99 ms` vs. `student_ce_fp32` at `13.00 ms`) show ~30% latency variance on CPU.
- **Quantization recipe mismatch:** `teacher_int8` uses MatMul-only per-channel quantization while `student_kd_int8` and `student_ce_int8` use the earlier default dynamic INT8 recipe, so INT8 sizes and F1 drops are not directly comparable; the test set was already used once so students were not re-quantized.
- **Unpaired bootstrap CIs:** The reported 95% confidence intervals are unpaired bootstrap intervals, not paired.

## Reproduction

```bash
# 1. Core CPU environment (lint, tests, TF-IDF baseline)
pip install -r requirements.txt
ruff check .
pytest

# 2. Export & CPU benchmark environment (requires HF_TOKEN in .env for private models)
pip install -r requirements-export.txt
python -m src.export.export_onnx
python -m src.export.eval_and_bench

# 3. One-time final test evaluation
python -m src.eval.final_test --final
```
