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

### Why the baseline plateaus (diagnostic, validation only)
Training the same model on more data barely helps:

| Train size | 2.5k | 5k | 10k | **20k** | 50k | 104k (whole pool) |
|---|---|---|---|---|---|---|
| Validation macro-F1 | 0.554 | 0.584 | 0.575 | **0.600** | 0.598 | 0.601 |

When five times more examples give nothing, the limit is not the amount of data
but either the representation (bag of words) or the labels themselves. About half
of all validation errors fall into six label pairs that all involve one of the two
catch-all classes (`Other`, `Other features, terms, or problems`). The largest,
*Investigation ↔ Other*, is mostly the same story told two ways: "I disputed an
error on my credit report and it was not fixed" (Investigation) versus "there is
an error on my credit report" (Incorrect information on your report → Other).

---

## Stage 2 — Prompted LLMs (Ollama)

### How it works
A large language model is given an instruction ("route this complaint to one of
these 9 categories"), the 9 one-line definitions from
`prompts/label_definitions.md`, and the complaint (first 2,000 characters). It is
not trained on our data at all; everything it knows about the categories comes
from the prompt.

- **Models:** `qwen2.5:7b` and `llama3.1:8b`, Ollama's default 4-bit quantisation
  (weights stored with 4 bits instead of 16, ~4.7 GB each; small quality loss,
  4× less memory), running on the laptop GPU (Apple M5).
- **Temperature 0:** always pick the most likely next token → deterministic answers
  (plus a fixed seed).
- **Structured output:** Ollama receives a JSON schema
  `{"issue": one of the 9 labels}` and constrains decoding so that only tokens that
  keep the output valid can be generated. Result: **0 parse failures in 12,000
  test calls**. Any failure would still have counted as a wrong answer.
- **Prompt order and caching:** the fixed part (instructions, definitions,
  examples) comes first and the complaint last. Ollama keeps the computed
  attention state (KV cache) of an identical prefix, so only the complaint's tokens
  are processed for each call: ~1.1 s per complaint even with the 2,300-token
  few-shot prompt.
- **Logging:** every call (prompt, raw output, parse status, latency, tokens in/out)
  goes to `runs/<model>__<prompt>__<split>.jsonl` (git-ignored, ~12 MB per 1,000
  calls because the full prompt is stored).

### Choosing the wording (300 validation items, then frozen)
| Wording | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| v1 — minimal instruction | 0.388 | 0.470 |
| **v2 — analyst role, "main problem", rules for the confusable pairs** | **0.470** | **0.483** |

v2 won for both models and was frozen as `prompts/zero_shot.txt`.
`prompts/few_shot.txt` is v2 plus one fixed training example per label
(`prompts/few_shot_examples.csv`, the most typical training complaint of each class:
closest to the class centroid in TF-IDF space). Few-shot was **not** tuned; on the
dev items it did not help (Qwen 0.447, Llama 0.476).

### Test results (3,000 complaints, 2025)
| Model | Macro-F1 [95% CI] | Accuracy | Median latency |
|---|---|---|---|
| Llama-3.1-8B few-shot | 0.466 [0.446, 0.484] | 0.493 | 1.18 s |
| Llama-3.1-8B zero-shot | 0.463 [0.443, 0.481] | 0.536 | 1.09 s |
| Qwen2.5-7B few-shot | 0.448 [0.428, 0.468] | 0.493 | 1.12 s |
| Qwen2.5-7B zero-shot | 0.432 [0.412, 0.448] | 0.494 | 1.31 s |
| *TF-IDF baseline, for reference* | *0.576 [0.556, 0.594]* | *0.637* | *0.3 ms* |

All prompted LLMs are about 0.11 macro-F1 below the baseline (paired bootstrap of
the best LLM vs baseline: −0.109 [−0.131, −0.087], p < 0.001) while being ~4,000×
slower. The models also have systematic biases: on the dev items Llama answered
"Purchase dispute" for 42% of complaints (true share 25%).

**Why can a TF-IDF baseline be hard to beat?** The labels are not "what the
complaint is about" in an abstract sense; they are *which menu item consumers
tend to click* for a given kind of story. The baseline learns exactly that
habit from 20,000 examples (e.g. which words go with complaints people file as
"Investigation"). A prompted LLM only has a one-line definition and its own idea
of the meaning, which often disagrees with how consumers use the menu. Bag-of-words
is also simply a good fit for this task: the categories are largely signalled by
keywords (fee, interest, application, close, dispute).

**When do LLMs win?** When there are few or no labelled examples (new category,
new product), when categories are defined by policy rather than by past
behaviour, when the task needs reasoning across the whole text (who did what,
negation, sarcasm), or when the output is richer than a label (summary, extracted
amounts, reason). And when they are fine-tuned on the labels — Stage 3.

---

## Stage 3 — LoRA fine-tuning of Qwen2.5-1.5B

### From a language model to a classifier
`AutoModelForSequenceClassification` takes the pretrained Qwen2.5-1.5B transformer
and replaces its "next word" output layer with a small new layer (the **score
head**: 1,536 numbers in → 9 class scores out). The transformer reads the whole
complaint; the hidden state of the **last token** (which, through attention, has
seen every earlier token) is passed to the head; softmax turns the 9 scores into
probabilities; training minimises cross-entropy (−log of the probability given to
the consumer's label).

### How LoRA works
Full fine-tuning would update all 1.5 B weights: 3 GB of weights plus gradients and
optimizer state (~4× more) — too much for a free GPU, and a 3 GB copy per task.

LoRA (Low-Rank Adaptation) freezes the original weights and learns a small
*correction* for selected weight matrices. For a matrix **W** (d × d, e.g.
1,536 × 1,536 in an attention projection) it learns two thin matrices **A**
(r × d) and **B** (d × r) and uses

    W' = W + (alpha / r) · B · A

- **r (rank) = 16**: the correction B·A can only change W along 16 directions.
  The bet behind LoRA is that adapting a pretrained model to a new task needs a
  low-dimensional change. Bigger r = more capacity and more parameters.
- **alpha = 32**: a scaling factor; the update is multiplied by alpha / r = 2. It
  sets how strongly the adapter speaks relative to the frozen weights and lets you
  change r without re-tuning the learning rate.
- **B starts at zero**, so at step 0 the model is exactly the pretrained model.
- **dropout 0.05** on the adapter input: light regularisation.
- **target modules q, k, v, o**: the four projections of every attention layer
  (query, key, value, output) in all 28 layers.
- The **score head is trained fully** (it is new, it has no pretrained values).

Trainable parameters: **4,371,968 of 1,548,100,096 = 0.28%**. The saved adapter is
~17 MB instead of 3 GB.

### Training set-up (spec values)
| Setting | Value | Meaning |
|---|---|---|
| max length | 512 tokens | longer complaints are cut (most are shorter) |
| epochs | 2 | each training complaint is seen twice |
| learning rate | 2e-4, 6% linear warm-up then linear decay | LoRA tolerates a higher LR than full fine-tuning |
| effective batch | 32 = micro-batch 4 × gradient accumulation 8 | gradients of 8 small batches are summed before one update: same maths as batch 32, a quarter of the memory |
| precision | base weights in bf16 (Apple GPU) / fp16 + loss scaling (CUDA); adapter in fp32 | half-precision halves memory and speeds up matrix maths; trainable weights stay fp32 for stable updates |
| gradient checkpointing | on | activations are recomputed in the backward pass instead of stored |
| evaluation | validation macro-F1 every half epoch (4×) | the best of the 4 checkpoints is kept — chosen on validation, never on test |

**Why fine-tune a 1.5B model instead of prompting a 7B one?** Because the task is
to reproduce how consumers label complaints, and that is learned from the 20,000
labelled examples, not from general knowledge. A small model that has seen the
labels beats a larger model that has only read a definition. It is also cheaper
and faster at inference (1.5 B parameters vs 7–8 B, one forward pass, no
generation), returns calibrated probabilities for all 9 classes, and runs in
batches.

### Engineering notes (Apple GPU)
The first run on the laptop GPU ran out of memory (20 GB) and then crawled at >1
minute per step while swapping. Two fixes: gradient checkpointing on MPS, and
padding batches to a multiple of 64 tokens — Apple's MPS backend compiles and
caches a kernel graph per tensor shape, so fully dynamic padding produced hundreds
of shapes and ballooning memory. After the fixes: ~22 s per optimizer step.

On a 16 GB laptop the run is fragile: after step 980 of 1,250 (6 h 10 min) it
stalled for 40 minutes with the GPU busy but no progress — other applications
(including an 8 GB Docker VM) had pushed it into swap. `make lora-status`
(`tools/lora_status.py`) now shows a progress bar, time left, the validation
history and a STALLED warning; the trainer also saves the latest adapter at each
evaluation (`models/lora/last/`) so a killed run can continue with
`--resume-step N` instead of restarting.

### Results
| Checkpoint | Validation macro-F1 | Validation accuracy |
|---|---|---|
| step 312 (epoch 0.5) | 0.583 | 0.650 |
| **step 624 (epoch 1.0)** | **0.614** | **0.667** |
| step 936 (epoch 1.5) | 0.607 | 0.652 |
| *TF-IDF baseline* | *0.602* | — |

Training loss kept falling (0.87 → 0.66) between epoch 1 and 1.5 while validation
F1 went down: the model was starting to memorise the training set (overfitting).
The run was stopped at step 980 (see above) and the **epoch-1 checkpoint — the
best by validation macro-F1, as the spec prescribes — is the final adapter**.
The remaining 22% of steps (low learning rate, validation already declining)
were unlikely to change the choice; this is recorded as a deviation.

Test (3,000 complaints, 2025): **macro-F1 0.589 [0.570, 0.608], accuracy 0.663**;
125 s per 1,000 complaints batched on the Apple GPU, 0.12 s median for a single
complaint. The adapter, label map and training config are in `models/lora/`
(published as a release asset, see README).

---

## How cost per 1,000 complaints is computed

    cost per 1,000 = (seconds needed for 1,000 complaints) / 3600 × hourly price of the hardware

- **Seconds**: measured, not estimated. TF-IDF: batch prediction on CPU. Prompted
  LLMs: one call per complaint, as in production, so seconds per 1,000 = mean
  latency × 1,000. LoRA: batched inference on the GPU.
- **Hourly price** (`config.yaml → pricing`): an *assumption*, on-demand cloud
  list prices — CPU instance (~4 vCPU) $0.17/h, one NVIDIA T4 GPU $0.53/h. The
  laptop's own cost is not meaningful, so each model is priced on the cloud
  hardware it would run on. The LLMs were measured on an Apple M5 GPU, which is
  roughly comparable to a T4 for 4-bit 7B inference.
- What is **not** included: engineering time, idle capacity, storage, the one-off
  training cost of the LoRA adapter (hours of GPU, reported separately), and the
  much lower per-item cost of batched or quantised serving at scale.

**At bank scale.** A large card issuer may receive on the order of 10⁴–10⁵
complaints and complaint-like messages a month. Costs scale linearly:
10⁵ complaints × (cost per 1,000 / 1,000). Even for the slowest model this is
small money; what matters more at scale is **latency and throughput** (a 1-second
LLM call needs ~28 GPU-hours per 100k items, a TF-IDF model needs seconds on one
CPU) and **operational simplicity** (a 140k-weight linear model vs a GPU service).

---

## Stage 4 — Comparison and error analysis

### The table (3,000 test complaints from 2025, identical for every model)
| Model | Macro-F1 [95% CI] | Accuracy | Median / p95 latency | Cost per 1,000 |
|---|---|---|---|---|
| **Qwen2.5-1.5B LoRA** | **0.589** [0.570, 0.608] | 0.663 | 0.12 s / 0.23 s | $0.018 |
| TF-IDF + LogReg | 0.576 [0.556, 0.594] | 0.637 | 0.3 ms / 0.4 ms | $0.000004 |
| Llama-3.1-8B few-shot | 0.466 [0.446, 0.484] | 0.493 | 1.18 s / 1.96 s | $0.18 |
| Llama-3.1-8B zero-shot | 0.463 [0.443, 0.481] | 0.536 | 1.09 s / 1.79 s | $0.16 |
| Qwen2.5-7B few-shot | 0.448 [0.428, 0.468] | 0.493 | 1.12 s / 1.85 s | $0.17 |
| Qwen2.5-7B zero-shot | 0.432 [0.412, 0.448] | 0.494 | 1.31 s / 2.40 s | $0.20 |

Parse failures: 0 for every model (structured output). Per-class F1:
`report/tables/per_class_f1.csv`; confusion matrices: `report/figures/`.

**What the 95% interval means.** The test set is one sample of 3,000 complaints;
another sample would give a slightly different score. The bootstrap redraws 3,000
complaints *with replacement* 1,000 times, recomputes macro-F1 each time and takes
the 2.5th and 97.5th percentiles: the range the score would plausibly take on
another sample from the same population.

**Is LoRA really better than TF-IDF?** The intervals overlap, but overlap is not
the right test because both models are scored on the *same* complaints. The
**paired bootstrap** resamples complaints once per round and computes the
*difference* on that same resample, which cancels out "easy" vs "hard" samples:
LoRA − TF-IDF = **+0.013 [−0.004, +0.033], one-sided p = 0.084**. Not significant
at 5%: on this test set we cannot claim LoRA is better overall. (Best prompted
LLM vs TF-IDF: −0.109 [−0.131, −0.087], clearly worse.)

LoRA is better on 7 of 9 classes (Fees +0.08, Closing +0.06, Getting a card +0.04)
and worse on Advertising (−0.07) and Payments (−0.04).

### Error analysis: 50 errors read by hand
The two most confused pairs of the best model (LoRA, 1,011 errors of 3,000):
Other ↔ Investigation (114 errors) and Other features ↔ Purchase dispute (79).
25 random errors from each pair (seed 42) were read and classified
(`report/tables/error_annotations.csv`, one-line reason per complaint):

| Verdict | Count | Share [95% Wilson CI] |
|---|---|---|
| model error — the consumer label is right, the model is wrong | 26 | 52% [39%, 65%] |
| ambiguous — both labels are defensible, or the text is too vague | 14 | 28% [18%, 42%] |
| wrong consumer label — the model's label fits better | 10 | 20% [11%, 33%] |

(Wilson interval: a confidence interval for a proportion that behaves well for
small samples, unlike the simple ± 1.96·√(p(1−p)/n).)

**The ceiling.** If these shares hold for all errors, 48% of the 33.7% error rate
— about **16% of all test complaints — cannot be "fixed" by a better model**
when scored against consumer labels: the achievable accuracy is ~84%, not 100%.
Caveats: 50 errors from two pairs only (the pairs most likely to be noisy, so this
may overstate noise elsewhere), and a single annotator.

### A pattern found while reading: templated dispute letters
16 of the 25 Other ↔ Investigation errors were near-identical letters ("late
payment entries on my credit report ... 15 USC 1681e(b) and 1681i ..."). A
regular expression (`TEMPLATE_RE` in `src/error_analysis.py`) measures them:

| Split | Templated letters | Most common labels |
|---|---|---|
| train 2018–2023 | 0.4% | Other 34%, Closing 18% |
| validation 2024 | 6.4% | Investigation 71% |
| test 2025 | 5.8% | Other 47%, Investigation 30% |

The same letter is filed under different issues, and the convention shifted
between 2024 and 2025. No model can learn that from 2018–2023 data. Accuracy on
these letters: LoRA 0.26, TF-IDF 0.43, Llama zero-shot 0.52; on all other
complaints: LoRA 0.69, TF-IDF 0.65.

*Exploratory* (subgroup defined after looking at test errors, so not a pre-planned
test): on the 2,826 non-templated test complaints, LoRA − TF-IDF macro-F1 =
+0.034 [+0.014, +0.053], p = 0.001. The fine-tuned model is better on ordinary
complaints and loses the advantage on a drifting template wave — a temporal-drift
effect that a random split would have hidden.

---

## Stage 5 — Spike monitoring

### Series
Monthly complaint counts per issue, 2018-01 → 2026-06, computed three ways:
1. **CFPB labels** — the issue the consumer chose, for every filtered complaint
   with a narrative (199,745 complaints).
2. **Model predictions** — the same complaints, labelled by the model from the
   text alone. This is what a bank would have for its own incoming messages
   (emails, chat, call transcripts) where nobody picked a category.
3. **All complaints (control)** — every credit card complaint, with or without a
   published narrative, CFPB labels, from the live export (through 2026-11).
   Needed because the share of complaints whose narrative is published varies by
   month (40–48% normally, 27% in Feb 2026): a jump in series 1–2 can be a
   publication artefact rather than a real change.

### Detectors (upward spikes only)
1. **Trailing z-score.** For month t, take the previous 12 months, compute their
   mean μ and standard deviation σ, and z = (count − μ) / σ. Flag if z > 3: under
   stable conditions a month that high is very unusual. Simple and explainable;
   weakness: after a structural increase (trend), many months look high until
   the window catches up.
2. **STL residuals.** STL (Seasonal-Trend decomposition using LOESS) splits a series
   into a smooth **trend**, a 12-month **seasonal** pattern and a **residual**
   (what is left). A spike is a large residual: the month is far above what trend
   and season predict. Residuals are standardised robustly (median and 1.4826 ×
   median absolute deviation, so the spikes themselves do not inflate the scale);
   flag if > 3. More robust to trends and seasonality; weakness: it uses the whole
   series (including the future of the flagged month), so it is a retrospective
   tool, while the z-score works in real time.

### From flags to alerts
Each detector alone flags many points: on the model series 138 of 918
month × issue points (15%) are flagged by at least one detector — far too many
to send to a person. An **alert** is a point flagged by *both* detectors in the
same month: 27 alerts (2.9%). Each alert also records whether the consumer-label
series and the all-complaints control flagged the same month.

### Findings
With 2.9% of points alerting instead of 15%, the confirmed alerts
(`report/tables/monitoring_alerts.csv`) group into a few stories:

| When | Issue(s) | Also in all-complaints control? | Reading |
|---|---|---|---|
| 2020-04/05 | Fees/interest, Closing, Purchase, Other | partly | COVID-19 shock: cancelled travel, hardship, account closures |
| 2019-10/12, 2023-04 → 08 | Investigation | from 2023-06 | the wave of credit-report dispute letters (see Stage 4), peaking right before the issue was renamed in Aug 2023 |
| 2022-06 | Payments | yes | real payment-problem spike across all complaints |
| 2025-01 | Fees, Closing, Other features, Getting a card | yes (3 of 4) | broad jump in all credit card complaints |
| 2025-07 → 09 | Purchase, Other, Getting a card | no | only in narrative complaints: likely publication / template effects — exactly why the control series is needed |

Model-predicted counts track the consumer-label counts closely (the TF-IDF model
agrees with the consumer label on 70% of all 199,745 complaints, 64% on unseen
2025 test data), so alerts on the model series mostly coincide with alerts on the
label series: 17 of 27 model alerts are also confirmed on the CFPB-label series.

**Which model feeds monitoring.** The spec asks for the best model. LoRA is best
on test but not significantly (Stage 4), and labelling ~200k narratives with it
takes ~7 hours on the laptop GPU against seconds for TF-IDF. Monitoring works on
monthly *counts*, where a 1-point accuracy difference is invisible, so the
monitoring report uses TF-IDF (`monitoring.backend: tfidf`; switch to `lora` on a
GPU to rerun). Recorded as a deviation.

### How a bank would use it (operational risk / antifraud)
1. **Input.** Every incoming complaint-like message (email, chat, call-centre
   transcript, app review, regulator complaint) is classified on arrival — the
   bank's own messages have no consumer-chosen category, which is why the model
   series matters.
2. **Daily/weekly counts per issue** (monthly is too slow in practice) feed the
   two detectors. An alert confirmed by both opens a ticket for the owner of that
   issue: payments ops for "Payments", the fraud team for unauthorised charges,
   collections for "Fees/interest", product for "Getting a card".
3. **Triage.** The analyst reads 20–30 complaints from the spike (the model gives
   the list), looks for a common cause — one merchant, one release date, one
   region, one product version — and checks whether it is an artefact (e.g. a
   template letter campaign, a change in the intake form).
4. **Examples of what it catches before losses grow:** a billing bug charging a
   fee twice (Fees spike days after a release), a fraud wave at one merchant
   (Purchase/unauthorised spike), a broken payment channel (Payments spike), a
   misleading promotion (Advertising spike). Each day of earlier detection means
   fewer refunds, chargebacks, regulator complaints and customers lost.
5. **Feedback.** Confirmed incidents and false alarms are logged and used to tune
   thresholds per issue; the incident log becomes the labelled data for
   evaluating the monitor itself (precision of alerts, detection delay).

**What a false alarm costs.** Analyst time (an hour or two of reading and
checking per alert) and, more dangerously, *alert fatigue*: if most alerts are
noise, people stop reading them and miss the real one. A missed alert costs the
incident itself (refunds, fraud losses, fines) multiplied by every day of delay.
That trade-off is why raw flags (15% of points) are not sent to people, only
alerts confirmed by two detectors (2.9%), and why each alert carries the control
series check: a spike that is not in "all complaints" is a likely artefact.

---

## Stage 6 — API service
`src/api/` is a FastAPI app; the model is loaded once at start-up (lifespan).
- `GET /health` → `{"status": "ok", "backend": "tfidf", "model_version": "tfidf-logreg-C10.0"}`
- `POST /classify` `{"text": "..."}` → issue, probabilities for all 9 classes, model version.
- `POST /classify/batch` `{"texts": [...]}` → up to 100 texts per call.
- `MODEL_BACKEND=tfidf` (default, CPU, <1 ms) or `lora` (base model + adapter from
  `LORA_ADAPTER`, a local folder or a Hub id; needs the training extras).
- Validation by pydantic: text is stripped, must be 1–5,000 characters; batch must
  have 1–100 texts; anything else → 422 with a message saying which field and why.
- Docker: `python:3.11-slim`, only the API code and the TF-IDF model are copied,
  runs as a non-root user, with a health check. Image 668 MB.
- Tests (`pytest`, 24 tests): health, single prediction, batch, batch limit 101 →
  422, empty / whitespace / too long / missing / wrong type → 422, LLM answer
  parsing, metrics and bootstrap.

---

## Stage 7 — Pushing the score: what helped and what did not

The 9-class task as specified tops out around macro-F1 0.60 for every model. Beyond
the spec, I tried to push the score. All choices were made on validation, and test
was used once at the end.

### Tried on validation (TF-IDF unless stated)
| Idea | Validation macro-F1 | Verdict |
|---|---|---|
| Current baseline (2018–2023, 20k stratified) | 0.602 | — |
| Train on recent data only (2023; 2022–23; 2021–23) | 0.579 / 0.587 / 0.586 | worse: 2023 is dominated by the dispute-letter wave |
| All 104k training complaints | 0.601 | no gain (the learning curve is flat) |
| Word + character n-grams | 0.593 | no gain |
| Linear SVM | 0.604 | within noise |
| ModernBERT-base, full fine-tune, 4k complaints, 1 epoch (pilot) | 0.543 (1k val) | weaker than TF-IDF on the same data; a full run would take 3–7 h on the laptop |
| **LoRA + TF-IDF blend + per-class bias** | **0.637** (cross-fitted on two halves) | **kept** |

When very different models all stop at the same place, the limit is in the data, not
in the models.

### The ensemble
1. **Blend.** Both models give 9 probabilities. They are blended as
   `w · log p_LoRA + (1 − w) · log p_TF-IDF`, with w = 0.65 chosen on validation.
   The models make partly different mistakes, so averaging cancels some of them.
2. **Per-class bias.** A model trained with cross-entropy maximises accuracy, while
   macro-F1 rewards recall on small classes too. Adding a constant to each class
   score, found by coordinate ascent on validation, shifts that trade-off.
3. **Honest validation estimate.** The weight and biases were tuned on one half of
   validation and scored on the other, then the halves were swapped. That gives
   +0.023 over LoRA alone.

**Test result.** Macro-F1 **0.595** against 0.589 for LoRA alone: +0.006, p = 0.20,
not significant. Against TF-IDF it is **+0.019 [+0.004, +0.035], p = 0.004**,
significant. The gain shrank from validation to test because the biases are tuned to
the 2024 class mix: Investigation fell from 10% of complaints in 2024 to 5% in 2025.
This is the same temporal drift again.

### What the scores mean against a careful reading: a 300-complaint gold set
**Method.**
- 300 random test complaints (seed 42) were relabelled **blind**. The annotator saw
  only the text: no consumer label, no sub-issue, no model prediction.
- The rules are in `prompts/gold_guidelines.md`. One example: "this item on my report
  is wrong" is Other, while "I disputed it and they did not fix it" is Investigation.
- Each complaint got a gold label, a clarity flag (clear or ambiguous) and, for
  ambiguous complaints, the second defensible label.
- Code: `src/gold_eval.py`. Labels: `report/tables/gold_labels.csv`.

**Results.**

| System | Agreement with gold [95% CI] | On clear items (185) | Counting the 2nd label on ambiguous items |
|---|---|---|---|
| Consumer's own label | 0.627 [0.571, 0.679] | 0.746 | 0.743 |
| TF-IDF + LogReg | **0.697** [0.642, 0.746] | 0.784 | 0.820 |
| LoRA + TF-IDF ensemble | 0.683 [0.629, 0.733] | **0.789** | **0.837** |
| Qwen2.5-1.5B LoRA | 0.637 [0.581, 0.689] | 0.762 | 0.820 |
| Llama-3.1-8B zero-shot | 0.617 [0.561, 0.670] | 0.751 | 0.703 |
| Qwen2.5-7B zero-shot | 0.573 [0.517, 0.628] | 0.670 | 0.643 |

**What this shows.**
1. **38% of complaints are genuinely ambiguous** (115 of 300). For these, two labels
   are defensible.
2. **The consumer's own label matches a careful reading only 63% of the time.** The
   official labels used for every score in this project are about as noisy as the
   models.
3. **The models agree with the careful reading more than the consumers do.** TF-IDF
   beats the consumer label by **+7.0 pts [+0.7, +13.3]**, paired bootstrap. A model
   trained on thousands of noisy labels learns the *majority* convention, and that
   convention is closer to the text than a single consumer's click.
4. **The fine-tuned LoRA fits the consumer labels better than TF-IDF** (0.663 vs 0.637
   accuracy) **but not the gold labels** (0.637 vs 0.697). Part of what LoRA learned
   is the consumers' idiosyncrasies. This is a useful warning about what a bigger
   model buys on noisy labels.
5. **Prompted LLMs look much less bad against gold.** Llama-3.1-8B zero-shot scores
   0.617 against gold versus 0.507 against consumer labels on the same items. A
   large part of their gap was disagreement with consumer habits, not misreading.

**Caveats.**
- There was one annotator. The rules make the choices reproducible, but a second
  annotator and an agreement statistic (Cohen's κ) would make this stronger.
- 300 items give intervals of about ±5 pts.
- The annotator wrote the rules after reading many complaints in this project, so
  the gold set reflects one consistent reading, not an independent ground truth.

### Operational view (test, ensemble)
| Use | Result |
|---|---|
| Right issue is the top suggestion | 66.0% |
| Right issue is in the top 2 | 85.6% |
| Right issue is in the top 3 | **92.2%** |
| Accuracy on the 30% most confident complaints | **90.4%** |
| Accuracy on the 50% most confident complaints | 82.4% |
| Accuracy on the 70% most confident complaints | 77.0% |

A realistic deployment combines the two halves of this table:
- auto-route the most confident ~30% of complaints (about 90% correct, measured
  against noisy consumer labels);
- show an operator the top-3 suggestions for the rest.

The full set is in `report/tables/operational_metrics.csv`.

### Secondary view: merging overlapping categories
With Other features and Investigation merged into Other (7 classes), the ensemble
reaches macro-F1 **0.688** and accuracy **0.743**; TF-IDF reaches 0.661 and 0.706
(`report/tables/comparison_7class.csv`). This shows how much error sits between the
catch-all labels. It is not the headline metric: dropping categories makes the
number prettier but answers an easier question.

## Stage 8 — One category or two: flagging ambiguous complaints

### Why
The gold relabelling (Stage 7) showed that about 38% of complaints honestly fit two
categories. Forcing one label on them causes much of the "error". A more useful
service says:
- "this complaint is clearly about X", or
- "this one is ambiguous: X or Y".

The second answer can go to an operator or to both teams.

### The data (`src/ambiguity_data.py`)
| Part | Complaints | Ambiguous | Used for |
|---|---|---|---|
| Second relabelled set, validation half | 300 | 114 | tuning thresholds, prompt development, training the stacker |
| First gold set (Stage 7, test) | 300 | 115 | final scores |
| Second relabelled set, test half | 300 | 131 | final scores |
| Natural double-filings (test period) | 106 | 106 | recall check only |

- **The 600 new complaints** were labelled blind with the Stage 7 rules. Each
  ambiguous one got its second acceptable category. The most common pairs are:
  - Getting a credit card ↔ Other (a new account opened by fraud and now on the
    credit report);
  - Other ↔ Investigation (a credit-report item, with or without an earlier
    dispute);
  - Fees ↔ Payments (a late fee caused by a payment problem).
- **Natural double-filings** are word-for-word identical texts that consumers filed
  under two or more different categories. They show real human disagreement
  without any annotator. They are:
  - restricted to complaints whose copies never appear in training or validation;
  - de-duplicated by their first 50 characters, because many are the same
    template letter;
  - only 106 of them, so they serve as a recall check rather than the main test.

### The methods
1. **Threshold on a classifier's probabilities.**
   - Every classifier gives 9 probabilities. Let p1 be the best one and p2 the second.
   - If p2 / p1 ≥ τ, the complaint is flagged ambiguous and both categories are
     returned.
   - τ is chosen on the 300 validation complaints to maximise the macro-F1 of the
     clear / ambiguous decision.
   - The ratio is used, rather than p2 alone, because it means "how close the
     runner-up is to the winner": 0.9 means almost a tie.
2. **Ask the LLM.**
   - **Prompt v1** ([`prompts/ambiguity.txt`](prompts/ambiguity.txt)) asked for a
     primary category and an optional secondary one. On validation, Llama gave a
     secondary category for **90%** of complaints: precision 0.40, macro-F1 0.40.
     A secondary category always looks somewhat relevant to the model, so it
     almost always adds one.
   - **Prompt v2** ([`prompts/ambiguity_v2.txt`](prompts/ambiguity_v2.txt)) first
     asks for a decision, `"one"` or `"two"`, and says that background details do
     not make a complaint "two". It also says "when unsure, answer one". Now Llama
     said "two" only **3–5%** of the time.
   - **The lesson.** The hard yes/no answer of an LLM swings from one extreme to the
     other with small wording changes. It is badly calibrated: its confidence does
     not match how often it is right.
3. **Use the LLM's probability instead of its answer.**
   - Ollama can return the log-probability of each generated token. At the
     position where the model writes "one" or "two", we read both probabilities
     and compute p("two") = P(two) / (P(one) + P(two)).
   - This gives a continuous score, like a classifier's probability, and it is
     thresholded the same way (τ = 0.18, chosen on validation).
   - This idea was chosen on validation, after v2 turned out to under-flag. The
     test set was not looked at.
4. **Stacking.** A small logistic regression, trained on the 300 validation
   complaints, combines:
   - the ensemble's top probability and its p2 / p1;
   - the entropy of the 9 probabilities;
   - TF-IDF's and LoRA's own ratios;
   - whether TF-IDF and LoRA disagree on the top category;
   - the text length;
   - Llama's p("two") and whether Llama's category agrees with the ensemble's.

   The categories always come from the ensemble's top two.

### Results (600 test complaints, 41% ambiguous)
| System | Ambiguity macro-F1 [95% CI] | vs ensemble threshold |
|---|---|---|
| One label only | 0.371 | — |
| TF-IDF + threshold | 0.600 [0.561, 0.638] | −0.060, p = 0.004 |
| LoRA + threshold | 0.652 [0.612, 0.688] | −0.007, p = 0.71 |
| **Ensemble + threshold** | **0.659** [0.620, 0.698] | — |
| Llama, its own answer (v2) | 0.443 [0.409, 0.480] | −0.217, p < 0.001 |
| Llama, p("two") + threshold | 0.592 [0.549, 0.632] | −0.067, p = 0.016 |
| Stacked: ensemble + Llama p("two") | **0.685** [0.650, 0.720] | +0.026 [−0.014, +0.067], p = 0.21 |

**How to read it.**
- **Detection is possible but imperfect.** About 60% of the flags are right, and
  about 60–70% of ambiguous complaints are caught. Part of the limit is the
  annotation itself: "is a second label defensible?" is a judgement call, and a
  second annotator would disagree on some items.
- **The practical win is in the answer set.** With the flag, the gold category is
  among the returned categories 82% of the time, against 68.5% with one label. The
  cost is 1.4 categories per complaint on average.
- **The LLM sees something different.** Its p("two") barely correlates with the
  ensemble's ratio (r = 0.04). It even has a little information of its own
  (AUC 0.64 vs 0.71), which is why stacking helps. But the gain is not significant
  on 600 complaints, and it costs a ~2 s LLM call per complaint. So the API uses the
  plain ensemble threshold.
- **Natural double-filings.**
  - LoRA's threshold flags 75% of them, the ensemble's 50%, and Llama only 8%.
  - The consumers' categories on these complaints are themselves noisy, so primary
    accuracy there is low for every system (22–40%).
  - Half of these pairs (51 of 106) are Other ↔ Investigation: credit-report
    disputes. Llama reads such a letter as clearly about one thing.

### The web page
`make api` (TF-IDF) or `make api-ensemble`, then open http://localhost:8000. It is one
static file (`src/api/static/index.html`, plain JavaScript, no external libraries):
- **One complaint.** Paste a text, get the verdict, the categories and all 9
  probabilities. "Random labelled example" also shows the relabelled answer and
  whether the model got it.
- **A file.** Upload a CSV with `text` (and optionally `label`, `label2`). The page
  sends it to `/classify/batch` 100 rows at a time and computes:
  - accuracy;
  - "contains an acceptable label";
  - precision, recall and macro-F1 of the flag.

  The predictions can be downloaded. The built-in demo is 120 relabelled test
  complaints.
- On that demo, the ensemble backend gets the top category right 65% of the time,
  and its answer contains an acceptable label 93% of the time (ambiguity macro-F1
  0.66).

---

## Deviations from the spec (and why)
| Spec | What was done | Why |
|---|---|---|
| Data: live CSV export | CFPB FOIA narratives archive (21 files) + live export for the control series | the CFPB stopped publishing narratives on 2026-08-14; the live export no longer has the text column |
| Labels: raw Issue | one renamed Issue merged into its new name (5,625 rows) | same sub-issues, clean cut in Aug 2023; otherwise one class splits by date |
| LoRA on Colab T4, fp16 | trained on the laptop's Apple GPU (bf16 base weights, fp32 adapter); Colab notebook still provided | the Mac was available; MPS has no fp16 loss scaling, bf16 is the stable choice |
| LoRA: 2 epochs | stopped at step 980 of 1,250; best checkpoint (epoch 1) used | the run stalled on memory; validation was already declining after epoch 1 |
| Monitoring with the best model | TF-IDF predictions | LoRA not significantly better; 7 h vs seconds for 200k texts; counts are insensitive to a 1-point accuracy gap |
| Monitoring "to latest" | narratives to 2026-06, control series to 2026-11 | narrative publication share collapses in the last months before the stop |
| Error analysis: 2 most confused pairs | done, plus a reproducible check of templated letters across all models | the reading revealed a systematic pattern worth measuring |
| Hosted API model (optional) | not run | no API key provided |
| (beyond spec) | LoRA + TF-IDF ensemble, gold relabelling of 300 test complaints, operational metrics | to get the most out of the data and to measure the label ceiling directly |
| (beyond spec) | clear / ambiguous flag with a second category, 600 more relabelled complaints, LLM comparison, web page | about 40% of complaints fit two categories; a service should say so |

---

## Interview cheat sheet
1. **Date split, prompts on validation.** In production the model labels *future*
   complaints; a random split would leak the future (new templates, the renamed
   issue, 2025 events) into training and overstate quality. Choosing a prompt on
   the test set is fitting to the test set: its score would no longer be an
   honest estimate. Test was touched once per final model.
2. **Macro-F1.** Classes range from 25% (Purchase) to 5% (Advertising) of
   complaints. Accuracy rewards getting the big classes right; macro-F1 averages
   F1 over classes, so a model that ignores Investigation or Advertising is
   penalised. Example: Llama zero-shot has the highest LLM accuracy (0.536) but not
   the highest macro-F1.
3. **LoRA, r, alpha, 1.5B vs 7B.** Stage 3: W' = W + (alpha/r)·B·A, rank 16, scale 2,
   0.28% of weights trained. The fine-tuned 1.5B model scores 0.589 vs 0.466 for
   the best prompted 8B model, ~10× cheaper per complaint, because the labels encode
   consumer habits that must be learned from examples.
4. **TF-IDF hard to beat.** Stage 2 notes + learning curve: keywords carry most of
   the signal, 20k examples are plenty for a linear model (plateau at ~0.60 on
   validation), and the remaining errors are largely label noise. LLMs win with few
   labels, policy-defined categories, reasoning over the text, or richer outputs —
   and LoRA wins clearly on ordinary complaints (+0.034 macro-F1, exploratory).
5. **Label noise and the ceiling.** Stage 7, gold set: the consumer's own label
   matches a careful blind reading on only 63% of 300 test complaints, and 38% of
   complaints are genuinely ambiguous. Models already agree with the careful reading
   more than consumers do (TF-IDF 70%, +7 pts, significant). Against consumer labels,
   accuracy much above ~70–75% is out of reach for any model; the remaining gains
   come from better labels or a better task definition (top-k, abstention), not
   bigger models. (The 50-error reading in Stage 4 points the same way: 20% wrong
   labels, 28% ambiguous.)
6. **Cost.** Seconds per 1,000 × cloud hourly price: TF-IDF $0.000004, LoRA $0.018,
   prompted LLMs $0.16–0.20. At 100k complaints a month all are cheap in money;
   the differences that matter are throughput (seconds vs 3.5 vs 30+ GPU-hours) and
   running a GPU service at all.
7. **Monitoring → operational risk / antifraud.** Stage 5: alerts on per-issue counts
   route to the owning team; two-detector confirmation plus a control series keeps
   false alarms (analyst hours, alert fatigue) low; missed alerts cost refunds,
   fraud losses and regulator attention for every day of delay.
