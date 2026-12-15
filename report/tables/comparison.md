| Model | Macro-F1 [95% CI] | Accuracy | Parse failures | Median / p95 latency | Cost per 1,000 |
|---|---|---|---|---|---|
| LoRA + TF-IDF ensemble | **0.595** [0.576, 0.613] | 0.660 | 0.0% | 0.12 s / 0.23 s | $0.018 |
| Qwen2.5-1.5B LoRA | **0.589** [0.570, 0.608] | 0.663 | 0.0% | 0.12 s / 0.23 s | $0.018 |
| TF-IDF + LogReg | **0.576** [0.556, 0.594] | 0.637 | 0.0% | 0.3 ms / 0.4 ms | $3.6e-06 |
| Llama-3.1-8B few-shot | **0.466** [0.446, 0.484] | 0.493 | 0.0% | 1.18 s / 1.96 s | $0.18 |
| Llama-3.1-8B zero-shot | **0.463** [0.443, 0.481] | 0.536 | 0.0% | 1.09 s / 1.79 s | $0.16 |
| Qwen2.5-7B few-shot | **0.448** [0.428, 0.468] | 0.493 | 0.0% | 1.12 s / 1.85 s | $0.17 |
| Qwen2.5-7B zero-shot | **0.432** [0.412, 0.448] | 0.494 | 0.0% | 1.31 s / 2.40 s | $0.2 |

Per-class F1:

|                  |   TF-IDF + LogReg |   Qwen2.5-7B zero-shot |   Qwen2.5-7B few-shot |   Llama-3.1-8B zero-shot |   Llama-3.1-8B few-shot |   Qwen2.5-1.5B LoRA |   LoRA + TF-IDF ensemble |
|:-----------------|------------------:|-----------------------:|----------------------:|-------------------------:|------------------------:|--------------------:|-------------------------:|
| Purchase dispute |             0.84  |                  0.742 |                 0.761 |                    0.706 |                   0.735 |               0.858 |                    0.865 |
| Other features   |             0.448 |                  0.294 |                 0.32  |                    0.212 |                   0.263 |               0.464 |                    0.477 |
| Fees/interest    |             0.688 |                  0.598 |                 0.552 |                    0.596 |                   0.538 |               0.763 |                    0.726 |
| Getting a card   |             0.714 |                  0.529 |                 0.477 |                    0.58  |                   0.556 |               0.758 |                    0.767 |
| Payments         |             0.486 |                  0.242 |                 0.365 |                    0.258 |                   0.395 |               0.443 |                    0.463 |
| Investigation    |             0.314 |                  0.154 |                 0.258 |                    0.112 |                   0.234 |               0.321 |                    0.311 |
| Closing account  |             0.64  |                  0.642 |                 0.576 |                    0.647 |                   0.618 |               0.704 |                    0.702 |
| Advertising      |             0.589 |                  0.324 |                 0.394 |                    0.588 |                   0.56  |               0.524 |                    0.574 |
| Other            |             0.465 |                  0.362 |                 0.333 |                    0.468 |                   0.298 |               0.469 |                    0.472 |

Paired bootstrap (1000 resamples), difference in macro-F1:

- LoRA + TF-IDF ensemble − Qwen2.5-1.5B LoRA: +0.006 [-0.008, +0.018], one-sided p = 0.204
- LoRA + TF-IDF ensemble − TF-IDF + LogReg: +0.019 [+0.004, +0.034], one-sided p = 0.004
- Qwen2.5-1.5B LoRA − TF-IDF + LogReg: +0.013 [-0.004, +0.033], one-sided p = 0.084
- Llama-3.1-8B few-shot − TF-IDF + LogReg: -0.109 [-0.131, -0.087], one-sided p = 0.000
- Llama-3.1-8B zero-shot − TF-IDF + LogReg: -0.113 [-0.136, -0.089], one-sided p = 0.000
- Qwen2.5-7B few-shot − TF-IDF + LogReg: -0.127 [-0.150, -0.106], one-sided p = 0.000
- Qwen2.5-7B zero-shot − TF-IDF + LogReg: -0.144 [-0.167, -0.121], one-sided p = 0.000

Secondary view — Other features and Investigation merged into Other (7 classes):

| model                  |   macro_f1_7 |   accuracy_7 |
|:-----------------------|-------------:|-------------:|
| LoRA + TF-IDF ensemble |        0.688 |        0.743 |
| Qwen2.5-1.5B LoRA      |        0.675 |        0.728 |
| TF-IDF + LogReg        |        0.661 |        0.706 |
| Llama-3.1-8B few-shot  |        0.567 |        0.599 |
| Llama-3.1-8B zero-shot |        0.562 |        0.607 |
| Qwen2.5-7B few-shot    |        0.533 |        0.608 |
| Qwen2.5-7B zero-shot   |        0.51  |        0.562 |
