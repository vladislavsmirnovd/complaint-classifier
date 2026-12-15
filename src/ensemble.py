"""LoRA + TF-IDF ensemble with per-class bias tuned for macro-F1 (validation only).

1. Probabilities of both models on validation and test (LoRA probabilities are computed
   once with the saved adapter and cached in report/predictions/lora_probs_*.csv).
2. Blend in log space: score = w * log p_lora + (1 - w) * log p_tfidf.
   Two models that make different mistakes average out part of them.
3. Add one bias per class to the scores. A classifier trained with cross-entropy
   maximises accuracy; shifting class scores trades a little accuracy on big classes for
   recall on small ones, which is what macro-F1 rewards. Biases are found by coordinate
   ascent on validation.
4. w and the biases are chosen on validation; test is predicted once.

Also writes operational metrics for the final model: top-k accuracy and accuracy when
only the most confident complaints are automated (report/tables/operational_metrics.csv).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_labels, load_split, log_result, path  # noqa: E402
from src.metrics import macro_f1, summary  # noqa: E402

PRED = ROOT / "report" / "predictions"


def lora_probs(split: str, labels: list[str]) -> np.ndarray:
    f = PRED / f"lora_probs_{split}.csv"
    if not f.exists():
        from src.common import load_config
        from src.train_lora import ADAPTER_DIR, load_model, make_loader, pick_device, predict
        cfg = load_config()
        device, dtype, _ = pick_device()
        tok, model = load_model(cfg, labels, device, dtype, adapter=path("models_dir") / ADAPTER_DIR)
        df = load_split(split).reset_index()
        loader, order = make_loader(tok, df.narrative, None, cfg["lora"]["max_length"], 16, False, 0)
        _, p = predict(model, loader, order, device, dtype, labels)
        pd.DataFrame(p, columns=labels).assign(complaint_id=df.complaint_id.values).to_csv(f, index=False)
    d = pd.read_csv(f)
    ids = load_split(split).reset_index().complaint_id.values
    assert (d.complaint_id.values == ids).all()
    return d[labels].values


def tfidf_probs(split: str, labels: list[str]) -> np.ndarray:
    pipe = joblib.load(path("models_dir") / "tfidf.joblib")["pipeline"]
    p = pipe.predict_proba(load_split(split).narrative)
    return p[:, [list(pipe.classes_).index(l) for l in labels]]


def main() -> None:
    labels = load_labels()
    L = np.array(labels)
    yv = load_split("validation").label.values
    lv, tv = np.log(lora_probs("validation", labels) + 1e-9), np.log(tfidf_probs("validation", labels) + 1e-9)
    f = lambda S: macro_f1(yv, L[S.argmax(1)], labels)

    w = max(np.round(np.linspace(0, 1, 21), 2), key=lambda w: f(w * lv + (1 - w) * tv))
    sv = w * lv + (1 - w) * tv
    b = np.zeros(len(labels))
    for _ in range(3):
        for j in range(len(labels)):
            grid = np.round(np.linspace(-1.5, 1.5, 31), 2)
            b[j] = max(grid, key=lambda d: f(sv + np.r_[b[:j], d, b[j + 1:]]))
    print(f"[ens] validation: LoRA {f(lv):.4f} | TF-IDF {f(tv):.4f} | blend w={w} {f(sv):.4f} | "
          f"blend+bias {f(sv + b):.4f}")
    print("[ens] biases:", dict(zip(labels, b.round(2))))

    # test, once
    test = load_split("test").reset_index()
    lt, tt = np.log(lora_probs("test", labels) + 1e-9), np.log(tfidf_probs("test", labels) + 1e-9)
    st = w * lt + (1 - w) * tt + b
    pred = L[st.argmax(1)]
    pd.DataFrame({"complaint_id": test.complaint_id, "y_true": test.label, "y_pred": pred,
                  "parse_ok": True, "latency_s": np.nan}).to_csv(PRED / "ensemble.csv", index=False)
    lt_json = json.loads((PRED / "lora_timing.json").read_text())
    tf_json = json.loads((PRED / "tfidf_timing.json").read_text())
    (PRED / "ensemble_timing.json").write_text(json.dumps({
        "device": lt_json["device"],
        "batch_s_per_1000": lt_json["batch_s_per_1000"] + tf_json["batch_s_per_1000"],
        "single_median_s": lt_json["single_median_s"] + tf_json["single_median_s"],
        "single_p95_s": lt_json["single_p95_s"] + tf_json["single_p95_s"],
        "note": "LoRA + TF-IDF run side by side; timings added"}, indent=2))
    (ROOT / "report" / "tables" / "ensemble_params.json").write_text(
        json.dumps({"w_lora": float(w), "bias": dict(zip(labels, b.round(3).tolist()))}, indent=2))
    s = summary(test.label, pred, labels)
    log_result("ensemble", "lora+tfidf blend+bias", "test", s, w=float(w))
    print(f"[ens] TEST macro-F1 {s['macro_f1']:.4f} acc {s['accuracy']:.4f}")

    # operational view on test: top-k and selective accuracy of the ensemble
    P = np.exp(st - st.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    y = test.label.values
    order = np.argsort(-P, 1)
    rows = [{"metric": f"top-{k} accuracy", "coverage": 1.0,
             "value": float(np.mean([y[i] in L[order[i, :k]] for i in range(len(y))]))} for k in (1, 2, 3)]
    conf, ok = P.max(1), pred == y
    o = np.argsort(-conf)
    for cov in (0.3, 0.5, 0.7, 0.9):
        k = int(cov * len(o))
        rows.append({"metric": "accuracy on the most confident", "coverage": cov, "value": float(ok[o[:k]].mean())})
    op = pd.DataFrame(rows)
    op.to_csv(ROOT / "report" / "tables" / "operational_metrics.csv", index=False)
    print(op.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
