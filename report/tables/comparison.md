| Model | Macro-F1 [95% CI] | Accuracy | Parse failures | Median / p95 latency | Cost per 1,000 |
|---|---|---|---|---|---|
| TF-IDF + LogReg | **0.576** [0.556, 0.594] | 0.637 | 0.0% | 0.3 ms / 0.4 ms | $0.0000 |
| Llama-3.1-8B few-shot | **0.466** [0.446, 0.484] | 0.493 | 0.0% | 1.18 s / 1.96 s | $0.1791 |
| Llama-3.1-8B zero-shot | **0.463** [0.443, 0.481] | 0.536 | 0.0% | 1.09 s / 1.79 s | $0.1639 |
| Qwen2.5-7B few-shot | **0.448** [0.428, 0.468] | 0.493 | 0.0% | 1.12 s / 1.85 s | $0.1689 |
| Qwen2.5-7B zero-shot | **0.432** [0.412, 0.448] | 0.494 | 0.0% | 1.31 s / 2.40 s | $0.2037 |

Per-class F1:

|                  |   TF-IDF + LogReg |   Qwen2.5-7B zero-shot |   Qwen2.5-7B few-shot |   Llama-3.1-8B zero-shot |   Llama-3.1-8B few-shot |
|:-----------------|------------------:|-----------------------:|----------------------:|-------------------------:|------------------------:|
| Purchase dispute |             0.84  |                  0.742 |                 0.761 |                    0.706 |                   0.735 |
| Other features   |             0.448 |                  0.294 |                 0.32  |                    0.212 |                   0.263 |
| Fees/interest    |             0.688 |                  0.598 |                 0.552 |                    0.596 |                   0.538 |
| Getting a card   |             0.714 |                  0.529 |                 0.477 |                    0.58  |                   0.556 |
| Payments         |             0.486 |                  0.242 |                 0.365 |                    0.258 |                   0.395 |
| Investigation    |             0.314 |                  0.154 |                 0.258 |                    0.112 |                   0.234 |
| Closing account  |             0.64  |                  0.642 |                 0.576 |                    0.647 |                   0.618 |
| Advertising      |             0.589 |                  0.324 |                 0.394 |                    0.588 |                   0.56  |
| Other            |             0.465 |                  0.362 |                 0.333 |                    0.468 |                   0.298 |

Paired bootstrap (1000 resamples): macro-F1(Llama-3.1-8B few-shot) − macro-F1(TF-IDF + LogReg) = -0.109 [-0.131, -0.087], one-sided p = 0.000
