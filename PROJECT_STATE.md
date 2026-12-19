# Project State

## Current Phase
- **Phase 1:** Complete
- **Next Phase:** Phase 2 — Fine-tune teacher (Kaggle/Colab GPU)

## Phase Tracker
- [x] Phase 0: Scaffold + dataset decision
- [x] Phase 1: Baselines (no deep learning) and evaluation harness
- [ ] Phase 2: Fine-tune teacher (Kaggle/Colab GPU)
- [ ] Phase 3: LLM few-shot baseline (free API)
- [ ] Phase 4: Distillation (Kaggle/Colab GPU)
- [ ] Phase 5: ONNX export, INT8 quantization, CPU benchmark
- [ ] Phase 6: Final evaluation, report, demo, release

## Key Decisions
1. **Language & Dataset:** Hindi (`hi-IN`) using `AmazonScience/massive` (`CC-BY-4.0`, 60-class intent classification, 11,514 train / 2,033 val / 2,974 test). Chosen over `IndicSentiment` (IndicXTREME) because `IndicSentiment` has no training split (156 dev / 1,000 test only).
2. **Dataset Loading:** Using `refs/convert/parquet` (`ed58ac423a2f4121720918bf5301577edce4ffd3`) with `locale == "hi-IN"` filtering and `id` deduplication, because `datasets==5.2.0` no longer supports script-based datasets (`massive.py`).
3. **Working Rules:** Persisted in `.gemini/GEMINI.md`.


## Phase 2 — Teacher Selection (Completed)

- **Frozen Teacher:** `google/muril-base-cased` (`lr=1e-4`, `epochs=15`, `patience=3`, `seed=42`, `best_epoch=10`)
- **Teacher HF Repo ID (private):** `chsachin/indic-muril-base-lr1e-4`
- **Selection Criterion:** Validation `macro_f1` (single seed `42`). Test split was not touched.
- **Caveat:** The validation `macro_f1` gap between MuRIL (`0.8357`) and XLM-R (`0.8310`) is too small (`+0.0047`) to claim one backbone is definitively better, and XLM-R's `best_epoch` was `15` (the last epoch).

### Validation Comparison Table (2,033 samples)

| System | Backbone / Config | Val Macro-F1 | Val Accuracy | Best Epoch | Train Time (s) |
|---|---|---:|---:|---:|---:|
| TF-IDF + LogReg | `baseline_tfidf` | 0.8059 | 0.8288 | — | — |
| Teacher (MuRIL) | `google/muril-base-cased`, `lr=1e-4` | **0.8357** | 0.8534 | 10 | 976.33 |
| Candidate (XLM-R) | `xlm-roberta-base`, `lr=3e-5` | 0.8310 | **0.8682** | 15 | 1267.20 |

### Teacher Error Analysis vs TF-IDF (Validation, `n=2,033`)

- **Sample-level agreement:** `both_right=1610`, `both_wrong=223`, `muril_fixed=125`, `muril_broke=75` (net `+50` correct predictions).
- **Top improved classes (per-class F1, with support):**
  - `general_greet` (`sup=2`): `0.6667` → `1.0000` (`+0.3333`)
  - `iot_hue_lighton` (`sup=5`): `0.6000` → `0.9091` (`+0.3091`)
  - `iot_wemo_on` (`sup=7`): `0.8000` → `1.0000` (`+0.2000`)
  - `audio_volume_mute` (`sup=15`): `0.7429` → `0.9032` (`+0.1604`)
  - `music_likeness` (`sup=16`): `0.6250` → `0.7778` (`+0.1528`)
  - `qa_maths` (`sup=13`): `0.6400` → `0.7826` (`+0.1426`)
- **Top regressed classes (per-class F1, with support):**
  - `cooking_query` (`sup=2`): `0.4000` → `0.0000` (`-0.4000`)
  - `iot_wemo_off` (`sup=5`): `0.9091` → `0.8000` (`-0.1091`)
  - `iot_coffee` (`sup=14`): `1.0000` → `0.9333` (`-0.0667`)
  - `iot_hue_lightdim` (`sup=17`): `0.9375` → `0.8750` (`-0.0625`)
  - `takeaway_order` (`sup=20`): `0.8108` → `0.7692` (`-0.0416`)


## Phase 3 — LLM Few-Shot Baseline (Completed)

- **Model:** `gemini-3.5-flash-lite` (free tier, `2026-12-16T18:45:22+00:00`)
- **Evaluation Subset:** Fixed stratified validation subset of `300` samples (`results/val_subset_300_ids.json`). Test split was not touched.
- **Prompting & Caching:** 15-shot examples from `train` split only, compact 60-label list, batched `15` utterances/request (`20` requests), cached on disk (`results/llm_cache/`).
- **Operational Metrics:** `total_latency_sec=81.63` (`4.08s/req`), `input_tokens=19,191`, `output_tokens=6,353`, `invalid_label_count=0` (`0.0%`).

### 300-Sample Stratified Validation Subset Comparison

| System | Accuracy | Macro-F1 |
|---|---:|---:|
| `gemini-3.5-flash-lite` (15-shot) | 0.8067 | 0.7918 |
| `baseline_tfidf` (TF-IDF + LogReg) | 0.7967 | 0.7992 |
| `teacher` (`google/muril-base-cased`, `lr=1e-4`) | **0.8200** | **0.8140** |


## Phase 4 — Student Distillation (Completed)

- **Student Backbone:** `distilbert/distilbert-base-multilingual-cased` (`lr=5e-5`, `epochs=15`, `patience=3`, `batch_size=32`, `seed=42`, single seed)
- **Teacher:** `chsachin/indic-muril-base-lr1e-4` (`T=4.0`, `alpha=0.5` for KD)
- **Note:** Single-seed (`42`) comparison only; the `+0.0053` validation `macro_f1` difference between KD and CE is within single-seed variance/noise, so we do not claim KD helps over CE. Test split was not touched.

| System | Config | Val Macro-F1 | Val Accuracy | Best Epoch | Train Time (s) |
|---|---|---:|---:|---:|---:|
| `student_ce` | Cross-Entropy only | 0.7849 | 0.8318 | 13 | 552.97 |
| `student_kd` | Knowledge Distillation (`T=4.0`, `alpha=0.5`) | 0.7902 | 0.8396 | 15 | 636.02 |


## Phase 6 — Final Test Evaluation (Finalists Locked Before `--final`)

- **Locked Finalists:** `baseline_tfidf`, `teacher_fp32`, `teacher_int8` (recovered via per-channel MatMul-only INT8), `student_kd_int8`, `student_ce_int8`.
