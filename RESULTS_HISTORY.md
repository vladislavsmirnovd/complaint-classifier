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
| 2026-12-15 | exploration | tfidf trained on 2023 / 2022-23 / 2021-23 / all 2018-23 | validation (3,000) | 0.5785 / 0.5867 / 0.5862 / 0.6007 | 0.619 / 0.625 / 0.626 / 0.637 | recency does not help |
| 2026-12-15 | exploration | tfidf word+char n-grams; LinearSVC C=0.3 (2022-23 data) | validation (3,000) | 0.5929 / 0.6039 | 0.630 / 0.650 | no gain |
| 2026-12-15 | exploration | ModernBERT-base full fine-tune, 4k items, 1 epoch (pilot) | validation (1,000) | 0.5429 | 0.596 | not pursued |
| 2026-12-15 | ensemble-dev | LoRA+TF-IDF blend + per-class bias, cross-fitted halves | validation (2×1,500) | 0.6365 | | +0.023 over LoRA alone |
| 2026-12-15 | ensemble | blend w=0.65 + bias (tuned on full validation) | test (3,000) | 0.5952 [0.5757, 0.6128] | 0.6603 | vs TF-IDF +0.019 p=0.004; vs LoRA +0.006 p=0.20 |
| 2026-12-15 | operational | ensemble top-1/2/3 accuracy; acc at 30% / 50% coverage | test (3,000) | | 0.660 / 0.856 / 0.922; 0.904 / 0.824 | |
| 2026-12-15 | gold | consumer label / TF-IDF / ensemble / LoRA vs blind gold | test gold (300) | 0.567 / 0.650 / 0.632 / 0.594 | 0.627 / 0.697 / 0.683 / 0.637 | 38% of items ambiguous; TF-IDF − consumer +0.070 [+0.007, +0.133] |
| 2026-12-15 | secondary | 7 classes (Other features + Investigation merged into Other), ensemble / TF-IDF | test (3,000) | 0.6878 / 0.6611 | 0.743 / 0.706 | secondary view only |
| 2026-12-15 | ambiguity-dev | Llama-3.1-8B prompt v1 (primary + optional secondary) | ambiguity validation (300) | amb. macro-F1 0.397 | primary 0.657 | flags 90%; dropped |
| 2026-12-15 | ambiguity-dev | Llama-3.1-8B prompt v2 hard answer, first 100 items | ambiguity validation (100) | amb. macro-F1 0.511 | primary 0.600 | flags 5%; switched to p(two) |
| 2026-12-15 | ambiguity-dev | ensemble threshold / stacked + LLM p(two) | ambiguity validation (300) | amb. macro-F1 0.700 / 0.780 | primary 0.683 | tuned here (in-sample) |
| 2026-12-15 | ambiguity | TF-IDF / LoRA / ensemble + threshold (τ 0.32 / 0.12 / 0.27) | ambiguity test (600) | amb. macro-F1 0.600 / 0.652 / 0.659 | primary 0.683 / 0.653 / 0.685 | answer contains gold 0.788 / 0.827 / 0.817 |
| 2026-12-15 | ambiguity | Llama-3.1-8B v2 hard answer / p(two) + threshold (τ 0.18) | ambiguity test (600) | amb. macro-F1 0.443 / 0.592 | primary 0.663 | p(two) vs ensemble −0.067 p=0.016 |
| 2026-12-15 | ambiguity | stacked: ensemble + Llama p(two) | ambiguity test (600) | amb. macro-F1 0.685 [0.650, 0.720] | primary 0.685 | vs ensemble threshold +0.026 [−0.014, +0.067] p=0.21 |
| 2026-12-15 | ambiguity | recall on natural double-filings: TF-IDF / LoRA / ensemble / Llama p(two) / stacked | natural (106) | | | 0.51 / 0.75 / 0.50 / 0.08 / 0.39 |
