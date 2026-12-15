# LLMs vs a classic model on bank complaints

The task: sort US credit card complaints from 2025 into 9 CFPB issue types. All models were compared on the same 3,000 test complaints, scored against the issue the consumer picked when filing.

The best model is a **LoRA-fine-tuned Qwen2.5-1.5B blended with TF-IDF + logistic regression**.

**Quality.** It reached **macro-F1 0.595** [95% CI 0.576–0.613].

| Compared with | Their macro-F1 | Difference |
|---|---|---|
| TF-IDF baseline alone | 0.576 | **+0.019** [+0.004, +0.035], p = 0.004 |
| Best zero-shot prompted LLM (Llama-3.1-8B) | 0.463 | +0.13 |
| Qwen2.5-7B zero-shot | 0.432 | +0.16 |

Few-shot examples did not close the gap for the prompted LLMs (0.466 at best).

**Cost per 1,000 complaints.**
- Ensemble: **$0.018**.
- Prompted 7–8B models: **~9× more**, $0.16–0.20.
- TF-IDF alone: **~5,000× less**, $0.000004. It stays within two points of the best model.

**Why the scores look low.** The consumer labels themselves are noisy. I relabelled 300 test complaints blind, without seeing any label or prediction, following [written rules](prompts/gold_guidelines.md).
- The consumer's own label agrees with that careful reading on only **63%** of complaints.
- TF-IDF agrees on **70%**, significantly more than the consumers (+7 pts [+1, +13]). The ensemble agrees on 68%.
- On the 62% of complaints with a single clearly right answer, the ensemble agrees on **79%**. Counting the second defensible label on ambiguous complaints, the figure is **84%**.

**How a bank would use it.**
- **Automation.** The ensemble's 30% most confident predictions are **90% accurate**, so they can be processed automatically.
- **Suggestions for operators.** For everything else, the right issue is among its top-3 suggestions **92%** of the time.

![Macro-F1 vs cost per 1,000 complaints](report/figures/f1_vs_cost.png)

| Model | Macro-F1 [95% CI] | Accuracy | Accuracy vs gold (300) | Median / p95 latency | Cost per 1,000 |
|---|---|---|---|---|---|
| **LoRA + TF-IDF ensemble** | **0.595** [0.576, 0.613] | 0.660 | 0.683 | 0.12 s / 0.23 s | $0.018 |
| Qwen2.5-1.5B LoRA | 0.589 [0.570, 0.608] | 0.663 | 0.637 | 0.12 s / 0.23 s | $0.018 |
| TF-IDF + LogReg | 0.576 [0.556, 0.594] | 0.637 | **0.697** | 0.3 ms / 0.4 ms | $0.000004 |
| Llama-3.1-8B few-shot | 0.466 [0.446, 0.484] | 0.493 | 0.530 | 1.18 s / 1.96 s | $0.18 |
| Llama-3.1-8B zero-shot | 0.463 [0.443, 0.481] | 0.536 | 0.617 | 1.09 s / 1.79 s | $0.16 |
| Qwen2.5-7B few-shot | 0.448 [0.428, 0.468] | 0.493 | 0.553 | 1.12 s / 1.85 s | $0.17 |
| Qwen2.5-7B zero-shot | 0.432 [0.412, 0.448] | 0.494 | 0.573 | 1.31 s / 2.40 s | $0.20 |
| *Consumer's own label* | — | — | *0.627* | — | — |

- **Columns.** "Macro-F1" and "Accuracy" are measured against consumer labels on 3,000 complaints. "Accuracy vs gold" is measured against the blind relabelling of 300 of them (95% CIs about ±5 pts; [`gold_eval.csv`](report/tables/gold_eval.csv)).
- **Ensemble.** The LoRA and TF-IDF probabilities are blended in log space, with per-class biases tuned for macro-F1. The weight and biases were chosen on validation only.
- **Parse failures.** None of the 12,000 LLM answers failed to parse.
- **Hardware.** Latency was measured on an Apple M5 GPU, and on CPU for TF-IDF.
- **Cost.** Measured seconds × an assumed cloud price: a T4 GPU at $0.53/h, a CPU instance at $0.17/h.
- **More detail.** Per-class F1, all paired tests and confusion matrices are in [`report/tables/comparison.md`](report/tables/comparison.md) and [`report/figures/`](report/figures).

## One category or two? Flagging ambiguous complaints
About 40% of complaints honestly fit two categories, for example "the account was closed **and** I was charged a fee". So the service also answers a second question: **is this complaint clear (one category) or ambiguous (two)?** If it is ambiguous, it names both categories.

**Data: 1,006 complaints with a known answer** ([`ambiguity_set.csv`](report/tables/ambiguity_set.csv), built by `src/ambiguity_data.py`).
- **900 relabelled blind.** These are the first 300 test complaints plus 600 new ones, 300 from validation and 300 from test. Each got a clear / ambiguous flag and, if ambiguous, a second acceptable category ([rules](prompts/gold_guidelines.md#second-set-600-more-complaints-for-the-ambiguity-task)).
- **106 "natural double-filings".** The same text was filed by consumers under two different categories, so real people disagreed about it.
- **In total 466 ambiguous and 540 clear.** The 300 validation complaints are used only for tuning; all scores below are on the 600 test complaints, of which 41% are ambiguous.

**Systems compared.**
- **Classifier + threshold.** Flag a complaint when the second-best probability is at least τ × the best. τ is tuned on validation.
- **Llama-3.1-8B asked directly.** The prompt asks it to decide "one" or "two", then name the categories (`src/ambiguity_llm.py`, [`prompts/ambiguity_v2.txt`](prompts/ambiguity_v2.txt)).
- **Llama-3.1-8B probability + threshold.** The same call, but the flag comes from the model's probability of the word "two" (from the token logprobs), with a threshold tuned on validation.
- **Stacked.** A logistic regression over the ensemble's confidence features plus Llama's p("two"), trained on validation.

| System (600 test complaints) | Flagged | Precision | Recall | Ambiguity macro-F1 [95% CI] | Answer contains the gold label |
|---|---|---|---|---|---|
| One label only (no flag) | 0% | — | 0% | 0.371 | 68.5% |
| TF-IDF + threshold | 41% | 0.53 | 0.52 | 0.600 [0.561, 0.638] | 78.8% |
| LoRA + threshold | 54% | 0.56 | 0.73 | 0.652 [0.612, 0.688] | 82.7% |
| **Ensemble + threshold** (used in the API) | 41% | 0.60 | 0.60 | **0.659** [0.620, 0.698] | 81.7% |
| Llama-3.1-8B, its own "one / two" answer | 4.5% | 0.70 | 0.08 | 0.443 [0.409, 0.480] | 67.0% |
| Llama-3.1-8B, p("two") + threshold | 31% | 0.55 | 0.42 | 0.592 [0.549, 0.632] | 72.8% |
| Stacked: ensemble + Llama p("two") | 49% | 0.60 | 0.72 | **0.685** [0.650, 0.720] | 82.2% |

- **Columns.** Precision and recall are for the "ambiguous" class. Ambiguity macro-F1 averages the F1 of "ambiguous" and "clear". "Answer contains the gold label" counts a hit when the gold label is among the 1 or 2 categories returned.
- **Showing a second category when a complaint is flagged lifts this hit rate from 68.5% to 82%**, at the cost of 1.4 labels per complaint on average.
- **The LLM is badly calibrated on this question.** With the first prompt it called **90%** of validation complaints ambiguous. With a stricter prompt it called only **4.5%** ambiguous. Its probability of "two" is a usable but weaker signal than the classifiers' (AUC 0.64 vs 0.71), and it is significantly worse than the ensemble threshold (−0.067, p = 0.016).
- **Adding Llama to the ensemble helps a little.** Its signal is almost uncorrelated with the ensemble's (r = 0.04). The stacked system gains +0.026 over the ensemble threshold, but that is **not significant** (CI [−0.014, +0.067], p = 0.21). It also needs an extra ~2 s LLM call per complaint. So the API uses the ensemble threshold.
- **Natural double-filings.** LoRA + threshold flags 75% of them, the ensemble 50%, and Llama p("two") only 8%.
- **Full results.** [`ambiguity_eval.csv`](report/tables/ambiguity_eval.csv) (also with the dev and natural subsets) and [`ambiguity_paired.csv`](report/tables/ambiguity_paired.csv). The method is explained in [NOTES Stage 8](NOTES.md#stage-8--one-category-or-two-flagging-ambiguous-complaints).

## What else is in here
- **Where the errors come from.** I read 50 errors of the LoRA model from its two most confused label pairs: 20% are wrong consumer labels and 28% are ambiguous complaints. In the 300-complaint relabelling, 38% of complaints are ambiguous. A large part of the remaining "error" is overlap between categories, not model failure.
- **What did not help.** None of these beat the baseline on validation:
  - training only on recent data;
  - giving TF-IDF 5× more data;
  - character n-grams;
  - an SVM;
  - a small ModernBERT encoder pilot.

  Details are in [NOTES](NOTES.md#stage-7--pushing-the-score-what-helped-and-what-did-not).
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
make eval       # ensemble, comparison table, bootstrap CIs, error analysis, gold-set and ambiguity evaluation, chart
make ambiguity  # ambiguity set, Llama-3.1-8B run through Ollama (~35 min), ambiguity evaluation
make monitor    # monthly spike monitoring
make api        # web page and API at http://localhost:8000
make test       # pytest (27 tests)
```

LoRA training needs a GPU:
- On Colab, use [`notebooks/train_lora_colab.ipynb`](notebooks/train_lora_colab.ipynb).
- Locally, run `pip install -r requirements-train.txt && make lora`.
- `make lora-status` shows a progress bar, time left and validation scores.

The trained adapter is attached to the [v1.0 release](../../releases/tag/v1.0) as `lora-adapter.zip`. It contains the adapter, label map, training config and training log. The base model is `Qwen/Qwen2.5-1.5B`.

Everything that drives the results is in [`config.yaml`](config.yaml): models, prices, sample sizes, paths and the random seed (42). The project rules are in [CONSTITUTION.md](CONSTITUTION.md). Every result ever produced is in [RESULTS_HISTORY.md](RESULTS_HISTORY.md), and changes are in [CHANGELOG.md](CHANGELOG.md).

## API and web page
```bash
make baseline        # creates models/tfidf.joblib
make api             # TF-IDF backend, CPU only
make api-ensemble    # LoRA + TF-IDF ensemble (needs the training dependencies and the adapter)
# or: docker build -t complaint-classifier . && docker run -p 8000:8000 complaint-classifier
```

Open **http://localhost:8000** for the web page:
- **Try one complaint.** Paste a text, or press "Random labelled example". The page shows the category, the clear / ambiguous verdict, the second category when there is one, and all 9 probabilities. For a labelled example it also says whether the model was right.
- **Check the model on a file.** Upload a CSV with a `text` column, and optionally `label` and `label2` (the second acceptable category for ambiguous complaints). The page classifies every row and, when labels are present, computes accuracy, "prediction contains an acceptable label" and precision / recall / F1 of the ambiguity flag. Predictions can be downloaded as CSV. A built-in demo set of 120 relabelled test complaints ([`src/api/static/demo.csv`](src/api/static/demo.csv)) is one click away.

![Web page](report/figures/web_ui.png)

```bash
$ curl -s -X POST localhost:8000/classify -H 'Content-Type: application/json' \
    -d '{"text": "My account was closed without notice and they still charged me the annual fee. I want the fee refunded."}'
{
  "issue": "Closing your account",
  "issues": ["Closing your account", "Fees or interest"],
  "ambiguous": true,
  "second_to_first_ratio": 0.6964,
  "probabilities": {"Closing your account": 0.5887, "Fees or interest": 0.41, "...": "7 more"},
  "model_version": "tfidf-logreg-C10.0"
}
```

Endpoints:
- `POST /classify` takes `{"text": ...}`. `issue` is the best category. `ambiguous` is true when p(second) / p(first) ≥ τ, and then `issues` lists both categories.
- `POST /classify/batch` takes `{"texts": [...]}`, up to 100 texts.
- `GET /health` returns the status and the loaded model; `GET /info` also returns the labels and τ.
- `GET /` is the web page; `GET /examples/demo.csv` is the demo set.

Backends (`MODEL_BACKEND`):
- `tfidf` is the default and runs on CPU.
- `lora` loads the base model plus the adapter set in `LORA_ADAPTER`, either a folder or a Hub id. It needs the training dependencies.
- `ensemble` blends both, with the weight and biases from `report/tables/ensemble_params.json`.

The threshold τ for each backend was tuned on 300 relabelled validation complaints and is stored in `src/api/ambiguity_params.json`. `AMBIGUITY_TAU` overrides it.

## Layout
```
config.yaml   Makefile   Dockerfile   CONSTITUTION.md   NOTES.md   RESULTS_HISTORY.md   CHANGELOG.md
data/         download.py, splits/ (complaint IDs; raw/ and processed/ are git-ignored)
prompts/      zero_shot.txt, few_shot.txt, few_shot_examples.csv, label_definitions.md, gold_guidelines.md,
              ambiguity.txt (v1), ambiguity_v2.txt, dev/
src/          prep, baseline, llm_classify, train_lora, train_encoder (pilot), ensemble,
              evaluate, error_analysis, gold_eval, ambiguity_data, ambiguity_llm, ambiguity_eval, monitor,
              api/ (service + static/ web page and demo set)
tests/        API, parsing and metrics tests
tools/        lora_status.py
notebooks/    train_lora_colab.ipynb
report/       tables/, figures/, predictions/ (per-model test predictions), results_history.jsonl
```
