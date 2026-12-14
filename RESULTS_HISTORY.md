# Results history

Append-only log of every result produced in this project (see Constitution §16).
Validation results are used for choices; test results are reported once per
frozen model. The machine-readable version, written by the scripts, is
`report/results_history.jsonl`.

| Date | Stage | Model / variant | Split (n) | Macro-F1 | Accuracy | Notes |
|------|-------|-----------------|-----------|----------|----------|-------|
| 2026-12-15 | baseline-tuning | tfidf-logreg C=0.1 | validation (3,000) | 0.5706 | 0.6267 | |
| 2026-12-15 | baseline-tuning | tfidf-logreg C=0.3 | validation (3,000) | 0.5898 | 0.6377 | |
| 2026-12-15 | baseline-tuning | tfidf-logreg C=1 | validation (3,000) | 0.6011 | 0.6460 | |
| 2026-12-15 | baseline-tuning | tfidf-logreg C=3 | validation (3,000) | 0.5988 | 0.6407 | |
| 2026-12-15 | baseline-tuning | tfidf-logreg C=10 | validation (3,000) | 0.6021 | 0.6447 | selected |
| 2026-12-15 | baseline-tuning | tfidf-logreg C=30 | validation (3,000) | 0.5916 | 0.6353 | |
| 2026-12-15 | baseline | tfidf-logreg C=10 (frozen) | test (3,000) | 0.5759 | 0.6367 | 0.13 s / 1,000 |
