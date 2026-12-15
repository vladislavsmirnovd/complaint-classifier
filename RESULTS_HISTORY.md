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
| 2026-12-15 | llm-prompt-dev | qwen2.5:7b zero-shot v1 | prompt_dev (300) | 0.3878 | 0.4433 | |
| 2026-12-15 | llm-prompt-dev | qwen2.5:7b zero-shot v2 | prompt_dev (300) | 0.4698 | 0.5200 | v2 selected |
| 2026-12-15 | llm-prompt-dev | llama3.1:8b zero-shot v1 | prompt_dev (300) | 0.4701 | 0.5167 | |
| 2026-12-15 | llm-prompt-dev | llama3.1:8b zero-shot v2 | prompt_dev (300) | 0.4834 | 0.5233 | v2 selected |
| 2026-12-15 | llm-prompt-dev | qwen2.5:7b few-shot (v2 + 9 examples) | prompt_dev (300) | 0.4471 | 0.5000 | frozen, no tuning |
| 2026-12-15 | llm-prompt-dev | llama3.1:8b few-shot (v2 + 9 examples) | prompt_dev (300) | 0.4759 | 0.5467 | frozen, no tuning |
| 2026-12-15 | diagnostic | tfidf-logreg C=10, train 2.5k / 5k / 10k / 20k / 50k / 104k | validation (3,000) | 0.554 / 0.584 / 0.575 / 0.600 / 0.598 / 0.601 | 0.609 / 0.630 / 0.624 / 0.645 / 0.638 / 0.637 | learning curve: plateau from 20k |
