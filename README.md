# LLMs vs a classic model on bank complaints

The task was to sort 3,000 US credit card complaints from 2025 into 9 CFPB issue types. On it, a **LoRA fine-tune of Qwen2.5-1.5B** scored best.

- **Quality.** It reached **macro-F1 0.589** [95% CI 0.570–0.608]. The TF-IDF + logistic regression baseline scored 0.576. The difference is +0.013 and **not statistically significant** (paired bootstrap p = 0.084). On ordinary, non-templated complaints LoRA is ahead by +0.034, p = 0.001. That is an exploratory result, see [NOTES](NOTES.md#a-pattern-found-while-reading-templated-dispute-letters).
- **Against prompted LLMs.** Zero-shot prompted LLMs scored far lower: Llama-3.1-8B 0.463, Qwen2.5-7B 0.432. Few-shot examples did not close the gap (0.466 at best).
- **Cost per 1,000 complaints.**
  - LoRA: **$0.018**.
  - Prompted 8B models: **~9× more**, $0.16–0.20.
  - TF-IDF: **~5,000× less**, $0.000004.
- **Conclusion.** For this task a linear model on word counts gets within about one point of the best fine-tuned LLM. It costs almost nothing and answers in a third of a millisecond.

![Macro-F1 vs cost per 1,000 complaints](report/figures/f1_vs_cost.png)

| Model | Macro-F1 [95% CI] | Accuracy | Median / p95 latency | Cost per 1,000 |
|---|---|---|---|---|
| **Qwen2.5-1.5B LoRA** | **0.589** [0.570, 0.608] | 0.663 | 0.12 s / 0.23 s | $0.018 |
| TF-IDF + LogReg | 0.576 [0.556, 0.594] | 0.637 | 0.3 ms / 0.4 ms | $0.000004 |
| Llama-3.1-8B few-shot | 0.466 [0.446, 0.484] | 0.493 | 1.18 s / 1.96 s | $0.18 |
| Llama-3.1-8B zero-shot | 0.463 [0.443, 0.481] | 0.536 | 1.09 s / 1.79 s | $0.16 |
| Qwen2.5-7B few-shot | 0.448 [0.428, 0.468] | 0.493 | 1.12 s / 1.85 s | $0.17 |
| Qwen2.5-7B zero-shot | 0.432 [0.412, 0.448] | 0.494 | 1.31 s / 2.40 s | $0.20 |

All six models were scored on the same 3,000 test complaints, all from 2025. None of the 12,000 LLM answers failed to parse.

- **Latency.** LLM latency was measured on an Apple M5 GPU. TF-IDF latency was measured on CPU.
- **Cost.** Measured seconds × an assumed cloud price: a T4 GPU at $0.53/h, a CPU instance at $0.17/h.
- **More detail.** Per-class F1 and confusion matrices are in [`report/tables/comparison.md`](report/tables/comparison.md) and [`report/figures/`](report/figures).

## What else is in here
- **How noisy the labels are.** I read 50 errors of the best model by hand. Of these, **20% are wrong consumer labels** and **28% are ambiguous complaints**. That puts the accuracy ceiling against these labels at about **84%** for *any* model.
- **A drift that only a date split reveals.** Near-identical credit-report dispute letters make up 0.4% of training data and 6% of 2024–25 complaints. Consumers filed them mostly under "Investigation" in 2024 and mostly under "Other" in 2025.
- **Spike monitoring.**
  - Coverage: monthly counts per issue, 2018-01 → 2026-06.
  - Series: consumer labels, model predictions, and an all-complaints control series.
  - Detectors: a trailing 12-month z-score and STL residuals.
  - Alerts: a month alerts only when both detectors agree. That gives 27 alerts instead of 138 raw flags: COVID-19 (2020-04/05), the 2023 dispute-letter wave, a broad January 2025 jump.
  - Outputs: [`report/figures/monitoring_small_multiples.png`](report/figures/monitoring_small_multiples.png) and [`report/tables/monitoring_alerts.csv`](report/tables/monitoring_alerts.csv).
- **[NOTES.md](NOTES.md)** explains every method in plain language. It also records every deviation from the plan and gives answers to the 7 interview questions.

![Monthly complaints per issue with flagged spikes](report/figures/monitoring_small_multiples.png)

## Data
The data comes from the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/).

The CFPB stopped publishing complaint narratives on 2026-08-14, and the live export no longer has the text column. Texts therefore come from the official CFPB narratives archive (21 zip files, ~1.4 GB). The live export is used only for the all-complaints control series.

Filtering:
- credit card products only;
- received from 2018-01-01;
- narrative of at least 50 characters.

That leaves 201,567 complaints. Labels are the 8 most frequent issues plus Other.

| Split | Received | Size |
|---|---|---|
| train | 2018-01 → 2023-12 | 20,000, stratified by class |
| validation | 2024 | 3,000, natural class mix |
| test | 2025 | 3,000, natural class mix |

Splits are by date. Complaint IDs are saved in `data/splits/`.

## Reproduce
```bash
make setup      # .venv with pinned dependencies (Python 3.11)
make data       # download the archive, filter, label, split
make baseline   # TF-IDF + logistic regression, C tuned on validation
make llm        # qwen2.5:7b and llama3.1:8b through Ollama (run `ollama serve` and pull both models first)
make eval       # comparison table, bootstrap CIs, error analysis, chart
make monitor    # monthly spike monitoring
make test       # pytest (24 tests)
```

LoRA training needs a GPU:
- On Colab, use [`notebooks/train_lora_colab.ipynb`](notebooks/train_lora_colab.ipynb).
- Locally, run `pip install -r requirements-train.txt && make lora`.
- `make lora-status` shows a progress bar, time left and validation scores.

The trained adapter is attached to the [v1.0 release](../../releases/tag/v1.0) as `lora-adapter.zip`. It contains the adapter, label map, training config and training log. The base model is `Qwen/Qwen2.5-1.5B`.

Everything that drives the results is in [`config.yaml`](config.yaml): models, prices, sample sizes, paths and the random seed (42). The project rules are in [CONSTITUTION.md](CONSTITUTION.md). Every result ever produced is in [RESULTS_HISTORY.md](RESULTS_HISTORY.md), and changes are in [CHANGELOG.md](CHANGELOG.md).

## API
```bash
make baseline                      # creates models/tfidf.joblib
docker build -t complaint-classifier .
docker run -p 8000:8000 complaint-classifier
```

```bash
$ curl -s localhost:8000/health
{"status":"ok","backend":"tfidf","model_version":"tfidf-logreg-C10.0"}

$ curl -s -X POST localhost:8000/classify -H 'Content-Type: application/json' \
    -d '{"text": "I was charged a late fee of $39 even though my payment was made two days before the due date. The bank refuses to reverse it."}'
{
  "issue": "Fees or interest",
  "probabilities": {
    "Advertising and marketing, including promotional offers": 0.0,
    "Closing your account": 0.0003,
    "Fees or interest": 0.9824,
    "Getting a credit card": 0.0,
    "Other": 0.0006,
    "Other features, terms, or problems": 0.0005,
    "Problem when making payments": 0.0153,
    "Problem with a company's investigation into an existing problem": 0.0006,
    "Problem with a purchase shown on your statement": 0.0004
  },
  "model_version": "tfidf-logreg-C10.0"
}

$ curl -s -X POST localhost:8000/classify -H 'Content-Type: application/json' -d '{"text": "   "}'
{"detail":[{"type":"string_too_short","loc":["body","text"],"msg":"String should have at least 1 character","input":"   ","ctx":{"min_length":1}}]}
```

Endpoints:
- `POST /classify/batch` takes `{"texts": [...]}`, up to 100 texts.
- `GET /health` returns the status and the loaded model.

Backends:
- `MODEL_BACKEND=tfidf` is the default and runs on CPU.
- `MODEL_BACKEND=lora` loads the base model plus the adapter set in `LORA_ADAPTER`, either a folder or a Hub id. It needs the training dependencies.

## Layout
```
config.yaml   Makefile   Dockerfile   CONSTITUTION.md   NOTES.md   RESULTS_HISTORY.md   CHANGELOG.md
data/         download.py, splits/ (complaint IDs; raw/ and processed/ are git-ignored)
prompts/      zero_shot.txt, few_shot.txt, few_shot_examples.csv, label_definitions.md, dev/ (wordings tried)
src/          prep, baseline, llm_classify, train_lora, evaluate, error_analysis, monitor, api/
tests/        API, parsing and metrics tests
tools/        lora_status.py
notebooks/    train_lora_colab.ipynb
report/       tables/, figures/, predictions/ (per-model test predictions), results_history.jsonl
```
