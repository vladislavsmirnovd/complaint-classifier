# Project Constitution

These are the non-negotiable rules of this project. Every script, experiment and
document must follow them. If a rule has to be broken, the exception is written
down in `CHANGELOG.md` (what, why, impact) before the work is merged.

## I. The test set is sacred
1. The test split (complaints received in 2025) is fixed once, by saved complaint
   IDs in `data/splits/test_ids.csv`, and never regenerated.
2. The test set is never used to choose anything: prompts, hyperparameters,
   thresholds, checkpoints and label definitions are all chosen on validation.
3. Test metrics are computed only by `make eval`, after every model is frozen.

## II. Time is respected
4. Splits are by date, never random: train ⟶ validation ⟶ test move forward in
   time, the way a model is used in production.
5. Label vocabulary (top-8 issues + `Other`) is decided on the training period only.

## III. Every model is compared on equal terms
6. All models are scored on the same test items, with the same metric code.
7. Macro-F1 is the primary metric and always comes with a 95% bootstrap interval.
8. An LLM answer that cannot be parsed, or is not one of the allowed labels,
   counts as a wrong prediction. Rows are never dropped.
9. Every model that was tried is reported, including failures and weak results.

## IV. Reproducibility
10. One source of configuration: `config.yaml` (models, prices, sample sizes,
    paths). No magic numbers in code.
11. `RANDOM_SEED = 42` everywhere randomness exists.
12. Each deliverable is produced by a `make` target from a fresh clone.
13. Dependencies are pinned (`requirements.txt`, `requirements-train.txt`).
14. LLM calls run at temperature 0, and every call (prompt, raw output, parse
    status, latency, tokens) is logged to `runs/*.jsonl`.

## V. Honest record keeping
15. `CHANGELOG.md` records every change to code, data, prompts or config.
16. `RESULTS_HISTORY.md` records every result ever produced (validation and test),
    append-only. Old results are never edited or deleted, only superseded.
17. `report/results_history.jsonl` is the machine-readable twin, written by the
    scripts themselves.
18. Deviations from the original spec are listed in `NOTES.md` → *Deviations*.

## VI. Hygiene
19. Never commit API keys, tokens, the raw CFPB CSV, model weights or `runs/` logs.
20. Secrets are read from environment variables (`.env` is git-ignored).
21. Tests (`pytest`) must pass before a commit that touches `src/`.

## VII. Explainability
22. Every method is explained in plain language in `NOTES.md`, so the author
    can explain any number in the README out loud.
