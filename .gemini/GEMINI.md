# Project Working Rules (Non-Negotiable)

1. **Work phase by phase.** Do only the phase named by the user. At the end: run lint + tests, show the "Done when" checklist, update `PROJECT_STATE.md` and `LEARNINGS.md`, commit, push, and STOP.
2. **Never fabricate numbers.** Every metric in `README.md` must come from a saved file in `results/` produced by real code. If a run fails or looks bad, report it honestly.
3. **Test set discipline.** Tune only on train/validation. The **test split is evaluated once per final system** via an explicit `--final` flag, and each use is logged to `results/test_access_log.jsonl`.
4. **Same evaluation code for every system** (`src/eval/metrics.py`): accuracy, macro-F1, per-class F1, confusion matrix. Fixed random seeds; record seed, library versions, and config with every result.
5. **Verify, do not assume.** Check dataset licenses and current library APIs. If something differs from expectations, report and adapt.
6. **Keep scope tight.** Do not add unrequested features.
7. **Never commit secrets, datasets, or large model files.** Large artifacts go to Hugging Face Hub or are ignored via `.gitignore`. Keep `results/*.json` small and committed.
8. **Python 3.11+, type hints, `ruff` + `pytest`.** Small commits.
9. **Keep `PROJECT_STATE.md` and `LEARNINGS.md` updated.**
