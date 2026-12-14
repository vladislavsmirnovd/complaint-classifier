# Changelog

All notable changes to this project. Format: newest first; one entry per working
session or stage. Categories: **Added**, **Changed**, **Fixed**, **Removed**,
**Decision** (a methodological choice and its reason).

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
