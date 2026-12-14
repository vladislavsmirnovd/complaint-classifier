# NOTES — methods in plain language

This file explains every method used in the project and summarises each stage
with its key numbers. Read it top to bottom once; afterwards use it as a
reference. Rules of the project: [CONSTITUTION.md](CONSTITUTION.md).
Every result ever produced: [RESULTS_HISTORY.md](RESULTS_HISTORY.md).

---

## Stage 0 — Data

### Where the data comes from (and a surprise)
The CFPB Consumer Complaint Database collects complaints US consumers file
about financial companies. Each complaint has a product, an **issue** chosen by
the consumer from a fixed menu, and (if the consumer agreed) a free-text
**narrative** with personal details masked as `XXXX`.

**On 14 August 2026 the CFPB stopped publishing narratives.** The live export
(`complaints.csv.zip`) still has every complaint but the narrative column is gone,
and the public API no longer returns the text. The CFPB did publish all previously
released narratives as an official archive in its FOIA Electronic Reading Room
(21 zip files, complaints received 2011-12-01 → 2026-08-14, same columns as the
old export). `data/download.py` downloads that archive; it is the modelling source.

Consequence: data ends in August 2026, and the last months are incomplete
because a narrative is published only after the company responds (weeks of lag).
The 2025 test year is fully covered.

### Filtering
| Step | Rule | Why |
|---|---|---|
| Product | `Credit card` or `Credit card or prepaid card`, with sub-product `General-purpose credit card or charge card` or `Store credit card` | These are exactly the credit card values in the data (see `report/tables/product_values.csv`); prepaid, gift, payroll and government benefit cards are excluded. |
| Date | received ≥ 2018-01-01 | CFPB changed its issue menu in April 2017; earlier labels are not comparable. |
| Text | narrative ≥ 50 characters | Shorter texts carry almost no information. |

Result: **201,567 complaints** (2018-01 → 2026-07) out of 17.5 M in the archive.

### Taxonomy drift: one renamed label
In August 2023 the CFPB renamed the product (`Credit card or prepaid card` →
`Credit card`) and, with it, one issue:
`Problem with a credit reporting company's investigation into an existing problem`
→ `Problem with a company's investigation into an existing problem`.
The switch is a clean cut in the same month and both names have identical
sub-issues, so they are the same category; 5,625 old-name rows are mapped to the
new name (`config.yaml → data.issue_aliases`). Without this, the training period
would contain a label that never appears in validation or test.

### Labels
Label = Issue. The 8 most frequent issues **in the training period** (2018–2023)
are kept, the rest become `Other` → 9 classes (`report/tables/labels.csv`).
`Other` mostly contains *Trouble using your card*, *Incorrect information on your
report* and *Struggling to pay your bill*.

**Labels are noisy.** The consumer picks the issue from a menu when filing. A
complaint about a late fee caused by a lost payment can honestly be filed under
"Fees or interest" or "Problem when making payments". Part of every model's error
is therefore not a model mistake but disagreement with a noisy label; Stage 4
estimates how big that part is.

### Splits — by date, never random
| Split | Received | Size | Sampling |
|---|---|---|---|
| Train | 2018-01 → 2023-12 | 20,000 (pool 104,292) | stratified: class shares of the period kept exactly |
| Validation | 2024 | 3,000 (pool 35,332) | random, natural class mix |
| Test | 2025 | 3,000 (pool 41,508) | random, natural class mix |
| Monitoring | 2018-01 → latest | all 201,567 | — |

Two fixed subsets: `prompt_dev` (300 validation items, used to choose prompt
wording) and `test_subset` (1,000 test items, kept as a fallback if LLMs had been
too slow; they were not, so every model is scored on the full 3,000 test items).
IDs are saved in `data/splits/` and never regenerated.

**Why by date?** A model is trained on the past and used on the future. A random
split would put 2025 complaints into training and let the model "see the future":
new scams, new products, the 2023 rename. A date split measures what will really
happen in production, including drift. It usually gives a *lower* but *honest*
score.

**Why choose prompts and hyperparameters only on validation?** Every choice made
by looking at a dataset fits that dataset a little. If we picked the best prompt
on the test set, the test score would be optimistic: we would be reporting the
best of several tries, not the performance on unseen data. Validation absorbs
that optimism; test stays a clean, one-shot measurement.

---

## Stage 1 — Baseline: TF-IDF + logistic regression

### How it works
1. **TF-IDF** turns each text into a long vector with one number per word or word
   pair ("late fee", "annual fee"). The number is high when the term is frequent
   in this complaint (*term frequency*, taken as `1 + log(tf)` — "sublinear", so
   repeating a word 10 times is not 10× as important) and rare across complaints
   (*inverse document frequency* — "the" gets ~0, "chargeback" gets a lot).
   `min_df = 3`: a term must appear in ≥ 3 complaints, which removes typos and
   one-off IDs. Vocabulary: 140,390 uni- and bi-grams.
2. **Logistic regression** learns one weight per term per class and turns the
   weighted sum into class probabilities (softmax). `class_weight = balanced`
   makes mistakes on small classes cost more, so the model does not ignore them.
3. **C** is the inverse strength of regularisation: small C = simple model with
   small weights (may underfit), large C = weights fit training data closely (may
   overfit). Tried C ∈ {0.1, 0.3, 1, 3, 10, 30} on validation.

### Results
| C | 0.1 | 0.3 | 1 | 3 | **10** | 30 |
|---|---|---|---|---|---|---|
| Validation macro-F1 | 0.571 | 0.590 | 0.601 | 0.599 | **0.602** | 0.592 |

Frozen model (C = 10) on the 3,000 test complaints: **macro-F1 0.576,
accuracy 0.637**. Inference: **0.13 s per 1,000 complaints** in a batch, 0.4 ms for
a single complaint on one CPU core.

Per-class test F1: purchase dispute 0.84 · getting a card 0.71 · fees 0.69 ·
closing account 0.64 · advertising 0.59 · payments 0.49 · Other 0.47 · other
features 0.45 · **investigation 0.31**.
The investigation class is weakest: its content changed after the 2023 rename
(a burst of credit-report-dispute complaints), so 2018–2023 training data
describes it poorly for 2025 — a concrete example of drift that a random split
would have hidden.
