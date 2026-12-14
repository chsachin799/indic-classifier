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
