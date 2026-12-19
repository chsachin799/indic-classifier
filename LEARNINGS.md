# Learnings

## Phase 0
- **Script-based datasets in `datasets>=4.0`:** `load_dataset("AmazonScience/massive", "hi-IN")` fails on `datasets==5.2.0` with `RuntimeError: Dataset scripts are no longer supported, but found massive.py`.
  - **Fix:** Load `config="default"` from `revision="refs/convert/parquet"` (SHA `ed58ac423a2f4121720918bf5301577edce4ffd3`), filter `locale == "hi-IN"`, and deduplicate by `id`.

## Phase 1
- **TF-IDF + Linear Baseline (Validation):** `LinearSVC(C=2.0)` with word (1–2) + char_wb (3–5) TF-IDF achieved **macro-F1 = 0.8059** and **accuracy = 0.8288** on the 2,033-sample validation split (`11.3345 MB` on disk, `2.077 ms` p50 batch-1 CPU latency).
- **Error Analysis:**
  - Top confused pairs: `qa_factoid <-> general_quirky` (10 / 9), `general_quirky -> news_query` (8), `general_quirky -> calendar_set` (5), `news_query -> qa_factoid` (5).
  - Weakest classes by F1: `audio_volume_other` (0.0000), `cooking_query` (0.4000), `general_quirky` (0.4479), `iot_hue_lighton` (0.6000), `music_likeness` (0.6250). Broad/catch-all intents like `general_quirky` overlap heavily with `qa_factoid` and `news_query`.

## My Notes
*(Add your own notes, questions, and interview talking points here.)*


## Phase 2 Learnings
- **Teacher selection (`google/muril-base-cased`, `lr=1e-4`):** Selected on single-seed (`42`) validation `macro_f1` (`0.8357` vs `0.8310` for `xlm-roberta-base` `lr=3e-5`, and `0.8059` for TF-IDF). The `0.0047` `macro_f1` gap to XLM-R is too small to claim one backbone is better, and XLM-R's `best_epoch` was `15` (the final epoch).
- **Error analysis vs TF-IDF:** MuRIL fixed `125` TF-IDF errors and broke `75` (`+50` net), with largest gains on `general_greet` (`sup=2`), `iot_hue_lighton` (`sup=5`), `iot_wemo_on` (`sup=7`), `audio_volume_mute` (`sup=15`), and `music_likeness` (`sup=16`), while regressing on `cooking_query` (`sup=2`, `0.4000` → `0.0000`) and a few low-support IoT/order classes.


## Phase 3 Learnings
- **LLM Few-Shot (`gemini-3.5-flash-lite`, 15-shot):** Achieved `0.8067` accuracy / `0.7918` macro-F1 on the 300-sample stratified validation subset with `0` invalid labels (`19,191` input tokens, `6,353` output tokens, `81.63s` total latency across 20 batched requests).
- **Fair Subset Comparison:** On the exact same 300-sample subset, `gemini-3.5-flash-lite` trails the fine-tuned MuRIL teacher (`0.8140` macro-F1) and is roughly on par with TF-IDF (`0.7992` macro-F1), while costing ~4s/request and requiring external API calls.
- **Phase 4 Smoke Runs:** Real CE and KD training are verified on Kaggle GPU with `--max-train-samples 64 --max-val-samples 32 --epochs 1` (outputting to `/kaggle/working/smoke/`) before launching the full 15-epoch runs.


## Phase 4 Learnings
- **Student CE vs KD (single seed `42`):** `student_ce` achieved `0.7849` macro-F1 / `0.8318` accuracy (`best_epoch=13`, `552.97s`), while `student_kd` achieved `0.7902` macro-F1 / `0.8396` accuracy (`best_epoch=15`, `636.02s`). The `+0.0053` macro-F1 difference is within noise for a single seed, so we do not claim KD helps over CE.

## Phase 5 Learnings
- **Teacher INT8 recovery:** Default dynamic INT8 quantization collapsed `teacher_int8` (`0.4771` macro-F1 / `0.5475` acc). Switching to per-channel quantization on `MatMul` nodes only (`per_channel=True`, `op_types_to_quantize=["MatMul"]`, leaving embeddings and LayerNorm in fp32) recovered validation `macro_f1` to `0.8230` (`0.8416` acc).
- **Benchmark noise (~30%):** Identical architectures (`student_kd_fp32` at `9.99 ms` vs `student_ce_fp32` at `13.00 ms` p50 batch-1) show ~30% latency variance on CPU, so small latency differences are benchmark noise rather than real speedups.
- **INT8 student F1 drop:** Dynamic INT8 quantization slightly reduced student validation `macro_f1` (`student_kd`: `0.7902` → `0.7654`; `student_ce`: `0.7849` → `0.7706`).
- **Model size:** Student size (`519.91 MB` fp32, `132.72 MB` INT8) is dominated by the multilingual DistilBERT embedding matrix.
