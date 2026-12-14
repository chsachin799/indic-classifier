# Data Card: MASSIVE (`hi-IN`)

## Source & Revision

- **Dataset:** `AmazonScience/massive` (Multilingual Amazon SLURP for Slot-filling, Intent classification, and Virtual-assistant Evaluation)
- **Locale:** `hi-IN` (Hindi)
- **Task:** 60-class intent classification (`intent` column, `utt` text)
- **License:** `CC-BY-4.0`
- **Hub Revision Used:** `refs/convert/parquet` — commit SHA `ed58ac423a2f4121720918bf5301577edce4ffd3`
- **Why parquet revision?** `datasets>=4.0` (installed: `5.2.0`) no longer executes script-based datasets (`massive.py`). Loading `config="default"` from `refs/convert/parquet` and filtering `locale == "hi-IN"` avoids custom loading scripts.

## Splits & Size

Official MASSIVE `hi-IN` partitions (deduplicated by `id`):
- **Train:** 11,514 utterances
- **Validation (`dev`):** 2,033 utterances
- **Test:** 2,974 utterances
- **Total:** 16,521 utterances across 60 intent classes

## Known Caveats

1. **Translation / localization artifacts:** Utterances were localized from `en-US` by professional translators, so some phrasing reflects English-centric assistant commands or entities.
2. **Class imbalance:** 60 intent classes are not uniformly distributed; we report **macro-F1** alongside accuracy so rare intents are weighted equally.
3. **Parquet row multiplication:** In `refs/convert/parquet`, filtering `locale == "hi-IN"` yields 3x rows per split (34,542 / 6,099 / 8,922); `src/data/load.py` deduplicates by `id` to recover the exact 11,514 / 2,033 / 2,974 utterances.
