# Project State

## Current Phase
- **Phase 0:** Complete (pending final push & review)
- **Next Phase:** Phase 1 — Baselines (TF-IDF + Linear) & evaluation harness

## Phase Tracker
- [x] Phase 0: Scaffold + dataset decision
- [ ] Phase 1: Baselines (no deep learning) and evaluation harness
- [ ] Phase 2: Fine-tune teacher (Kaggle/Colab GPU)
- [ ] Phase 3: LLM few-shot baseline (free API)
- [ ] Phase 4: Distillation (Kaggle/Colab GPU)
- [ ] Phase 5: ONNX export, INT8 quantization, CPU benchmark
- [ ] Phase 6: Final evaluation, report, demo, release

## Key Decisions
1. **Language & Dataset:** Hindi (`hi-IN`) using `AmazonScience/massive` (`CC-BY-4.0`, 60-class intent classification, 11,514 train / 2,033 val / 2,974 test). Chosen over `IndicSentiment` (IndicXTREME) because `IndicSentiment` has no training split (156 dev / 1,000 test only).
2. **Dataset Loading:** Using `refs/convert/parquet` (`ed58ac423a2f4121720918bf5301577edce4ffd3`) with `locale == "hi-IN"` filtering and `id` deduplication, because `datasets==5.2.0` no longer supports script-based datasets (`massive.py`).
3. **Working Rules:** Persisted in `.gemini/GEMINI.md`.
