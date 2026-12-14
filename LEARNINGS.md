# Learnings

## Phase 0
- **Script-based datasets in `datasets>=4.0`:** `load_dataset("AmazonScience/massive", "hi-IN")` fails on `datasets==5.2.0` with `RuntimeError: Dataset scripts are no longer supported, but found massive.py`.
  - **Fix:** Load `config="default"` from `revision="refs/convert/parquet"` (SHA `ed58ac423a2f4121720918bf5301577edce4ffd3`), filter `locale == "hi-IN"`, and deduplicate by `id`.

## My Notes
*(Add your own notes, questions, and interview talking points here.)*
