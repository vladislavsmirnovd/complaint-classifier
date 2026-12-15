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
| 2026-12-15 | llm | llama3.1:8b few-shot (frozen) | test (3,000) | 0.4664 | 0.4930 | 0 parse failures; 1.18 s median |
| 2026-12-15 | llm | llama3.1:8b zero-shot (frozen) | test (3,000) | 0.4630 | 0.5360 | 0 parse failures; 1.09 s median |
| 2026-12-15 | llm | qwen2.5:7b few-shot (frozen) | test (3,000) | 0.4485 | 0.4933 | 0 parse failures; 1.12 s median |
| 2026-12-15 | llm | qwen2.5:7b zero-shot (frozen) | test (3,000) | 0.4320 | 0.4943 | 0 parse failures; 1.31 s median |
| 2026-12-15 | lora-smoke | qwen2.5-1.5b-lora, 4 steps / 128 items | validation (64 / 32) | 0.036 / 0.073 | | pipeline check only |
| 2026-12-15 | lora-validation | qwen2.5-1.5b-lora step 312 (epoch 0.5) | validation (3,000) | 0.5833 | 0.6500 | |
| 2026-12-15 | lora-validation | qwen2.5-1.5b-lora step 624 (epoch 1.0) | validation (3,000) | 0.6139 | 0.6657 | best -> final adapter |
| 2026-12-15 | lora-validation | qwen2.5-1.5b-lora step 936 (epoch 1.5) | validation (3,000) | 0.6070 | 0.6517 | run stalled at step 980 (memory), stopped |
| 2026-12-15 | lora-resume | resume from step 624 (Docker closed) | — | — | — | aborted at step 640 by decision to keep epoch-1 adapter |
| 2026-12-15 | lora | qwen2.5-1.5b-lora epoch 1 (frozen) | test (3,000) | 0.5894 | 0.6630 | 125 s / 1,000 batched (M5 GPU); 0.12 s median single |
| 2026-12-15 | comparison | LoRA − TF-IDF paired bootstrap | test (3,000) | +0.0135 [−0.0042, +0.0329] | | p = 0.084, not significant |
| 2026-12-15 | error-analysis | LoRA, 50 errors from 2 pairs | test | | | model error 52%, ambiguous 28%, wrong label 20%; ceiling ~84% acc |
| 2026-12-15 | exploratory | LoRA − TF-IDF on non-templated complaints | test (2,826) | +0.034 [+0.014, +0.053] | 0.688 vs 0.649 | post-hoc subgroup, p = 0.001 |
| 2026-12-15 | monitoring | tfidf predictions, 2018-01 → 2026-06 | 199,745 complaints | | 0.704 agreement | 138 raw flags -> 27 confirmed alerts (2.9% of points) |
