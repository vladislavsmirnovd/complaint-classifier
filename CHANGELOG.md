# Changelog

All notable changes to this project. Format: newest first; one entry per working
session or stage. Categories: **Added**, **Changed**, **Fixed**, **Removed**,
**Decision** (a methodological choice and its reason).

## [1.2.0] — 2026-12-15 — One category or two: ambiguity flag, LLM comparison, web page

### Added
- `report/tables/gold2_ids.csv`, `gold2_labels.csv`: 600 more complaints (300 validation, 300 test)
  relabelled blind, with a clear / ambiguous flag and a second category for ambiguous ones.
  The first 300 gold labels were completed with the same fields.
- `src/ambiguity_data.py`: the 1,006-complaint ambiguity set (900 relabelled + 106 natural
  double-filings) in `data/splits/ambiguity_set.parquet` / `report/tables/ambiguity_set.csv`,
  and the 120-row web demo set `src/api/static/demo.csv`.
- `src/ambiguity_llm.py`, `prompts/ambiguity.txt` (v1), `prompts/ambiguity_v2.txt`: Llama-3.1-8B
  through Ollama with a JSON schema; v2 asks for "one" / "two" first, and p("two") is read
  from token logprobs. Every call is logged to `runs/ambiguity__*.jsonl`.
- `src/ambiguity_eval.py`: thresholds on TF-IDF / LoRA / ensemble probabilities, the LLM
  (hard answer and p("two") + threshold) and a stacked logistic regression; bootstrap CIs and
  paired tests vs the ensemble threshold (`ambiguity_eval.csv`, `ambiguity_paired.csv`,
  `ambiguity_params.json`). Added to `make eval`; new target `make ambiguity`.
- API 1.1.0: `issues`, `ambiguous`, `second_to_first_ratio` in every answer; `ensemble` backend;
  `GET /info`; `GET /` web page (`src/api/static/index.html`) for one complaint or a CSV file,
  with scores when labels are given; `GET /examples/demo.csv`. `make api-ensemble`.
- 3 API tests (27 in total). NOTES Stage 8; README section and screenshot.

### Decision
- **API uses the ensemble threshold (τ = 0.27), not the stacked system.** Stacking with the LLM
  gains +0.026 ambiguity macro-F1 on test, not significant (p = 0.21), and costs a ~2 s LLM call.
- **Prompt v1 dropped** after validation: it flagged 90% of complaints. v2's hard answer flags
  only 3–5%, so its p("two") is thresholded instead. All of this was decided on validation.
- **Exception to Constitution §11 (seed 42).** The 600-complaint sample was drawn with seed 7, so
  it is a different draw from the Stage 7 gold sample. It is kept because the labels are tied to
  these IDs. The sampling code is in `src/ambiguity_data.py` and checks that it reproduces
  `gold2_ids.csv` exactly. Impact: none on the results; the sample is still random.

## [1.1.0] — 2026-12-15 — Beyond the spec: ensemble, gold set, operational metrics

### Added
- `src/ensemble.py`: LoRA + TF-IDF log-probability blend with per-class biases tuned for macro-F1 on
  validation; LoRA class probabilities cached in `report/predictions/lora_probs_*.csv`.
- `src/gold_eval.py`, `prompts/gold_guidelines.md`, `report/tables/gold_*`: blind relabelling of 300 test
  complaints and evaluation of consumer labels and all models against it.
- Operational metrics (top-k accuracy, accuracy vs coverage) and a secondary 7-class view.
- Paired bootstrap of every model vs the baseline and of the best vs the runner-up.
- `src/train_encoder.py` (ModernBERT full fine-tune) — pilot only.
- NOTES Stage 7; README headline rewritten around the ensemble, gold set and operational use.

### Decision
- **Headline stays the 9-class macro-F1 against consumer labels**; merged-class and top-k numbers are
  reported as secondary views, so the main metric is not made easier.
- **Encoder fine-tune not pursued**: the 4k-item pilot (0.543 on 1k validation) was weaker than TF-IDF
  on the same data and a full run would take 3–7 h on the laptop for an uncertain gain.

## [1.0.0] — 2026-12-15 — LoRA results, error analysis, monitoring alerts, README

### Added
- LoRA test predictions (`report/predictions/lora.csv`, timing) and LoRA in the comparison table.
- Hand annotation of 50 errors of the best model (`report/tables/error_annotations.csv`) and noise shares.
- Templated dispute-letter analysis per split and per model (`templated_letters_*.csv`).
- Confirmed monitoring alerts (both detectors agree) with control-series check (`monitoring_alerts.csv`).
- `make lora`, `make lora-status` and `tools/lora_status.py` (progress bar, ETA, validation history,
  stall warning); `--resume-step` and a per-evaluation `models/lora/last/` checkpoint in `train_lora.py`.
- README; NOTES sections for LoRA results, Stage 4, monitoring findings and bank usage, API,
  deviations, interview cheat sheet.
- LoRA adapter published as a GitHub release asset (v1.0).

### Changed
- F1-vs-cost chart: stacked labels for the prompted-LLM cluster, legend moved off the data.

### Decision
- **LoRA run stopped at step 980/1,250; epoch-1 checkpoint is final.** The run stalled for 40 min on
  memory (16 GB Mac with an 8 GB Docker VM). Validation F1 was already lower at epoch 1.5 (0.607) than at
  epoch 1 (0.614). A resume from step 624 was started and then cancelled to keep the project moving.
- **Monitoring uses TF-IDF predictions.** LoRA is not significantly better (p = 0.084) and would need
  ~7 h on the laptop GPU to label 200k narratives; counts are insensitive to a 1-point accuracy gap.
- **Subgroup result reported as exploratory.** The non-templated subset was defined after reading test
  errors, so its significant result is not a pre-registered claim.

## [0.3.0] — 2026-12-15 — Prompted LLMs, comparison, LoRA run

### Added
- Final prompted-LLM runs on the 3,000 test complaints (4 variants, 12,000 calls, 0 parse failures).
- `src/evaluate.py`: comparison table, bootstrap CIs, paired bootstrap, F1-vs-cost chart, confusion matrices.
- `src/error_analysis.py`: two most confused pairs, 50 fixed error samples, noise shares (Wilson CIs).
- `src/monitor.py`: monthly counts (CFPB labels, model predictions, all-complaints control series),
  trailing z-score and STL residual detectors, small-multiples chart, flags table.
- FastAPI service (`src/api/`), Dockerfile (CPU, TF-IDF backend), 24 pytest tests.
- `notebooks/train_lora_colab.ipynb`; `data/splits/split_texts.parquet` (11 MB, split texts only) so
  Colab / Docker / tests work from a fresh clone.
- Learning-curve diagnostic for the baseline (validation only).

### Changed
- Prompt wording frozen to v2 (better on the 300 dev items for both models).
- `train_lora.py`: gradient checkpointing on MPS as well as CUDA; `--micro-batch` override.

### Fixed
- MPS out-of-memory in the LoRA smoke test (20 GB at micro-batch 8 without checkpointing).
- Error samples are redrawn if the best model changes; cost column shows 2 significant digits.

### Decision
- **Monitoring window.** Narrative series end in 2026-06: the CFPB stopped publishing on 2026-08-14 and
  July 2026 is only ~23% published (normally 40–48%). The publication share also dips to 27% in
  2026-02, so an all-complaints control series (CFPB labels, live export) is added to tell real
  volume spikes from publication artefacts.
- **LoRA on the laptop.** Trained on the Apple M5 GPU (bf16 base weights) with micro-batch 4 ×
  gradient accumulation 8 = effective batch 32 (spec value); fp16 + GradScaler is used on CUDA.

## [0.2.0] — 2026-12-15 — Data and baseline

### Added
- `data/download.py`: downloads the CFPB FOIA narratives archive (21 zips).
- `src/prep.py`: filtering, labels, date splits, tables in `report/tables/`.
- `src/metrics.py`: shared metrics (macro-F1, bootstrap CI, paired bootstrap).
- `src/baseline.py`: TF-IDF + logistic regression, C tuned on validation.
- `src/llm_classify.py`, `prompts/label_definitions.md`, two zero-shot wordings in `prompts/dev/`.
- `src/select_examples.py`: one few-shot example per label from train.
- `Makefile`, pinned `requirements.txt`.

### Decision
- **Data source changed.** The live CFPB export has no narratives since 2026-08-14;
  narratives come from the official CFPB FOIA Reading Room archive (same schema).
- **Issue alias.** "Problem with a credit reporting company's investigation into an
  existing problem" (until Aug 2023) mapped to "Problem with a company's
  investigation into an existing problem" (from Aug 2023): same sub-issues, clean cut.
- **Train sampling.** "Stratified by class" implemented as proportional stratified
  sampling (exact class shares of the 2018–2023 pool).
- **Few-shot examples.** Chosen as the most typical training complaint of each class
  (closest to the TF-IDF class centroid, 300–900 chars) instead of a random pick:
  random picks looked mislabeled (label noise).
- **Full test set.** LLM latency on the M5 is 0.5–1.7 s per complaint (prefix KV-cache),
  so all models are scored on the full 3,000 test items, not the 1,000 subset.

## [0.1.0] — 2026-12-14 — Project setup

### Added
- Repository skeleton following the spec layout.
- `CONSTITUTION.md` (project rules), `CHANGELOG.md`, `RESULTS_HISTORY.md`.
- Python 3.11 virtual environment (matches the `python:3.11-slim` Docker image).

### Decision
- Python 3.11 locally, same as in Docker, to avoid "works on my machine" gaps.
- `statsmodels` added to dependencies (not in the spec list) because it provides
  the STL decomposition required by Stage 5.
