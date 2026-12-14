"""Stage 1 — baseline: TF-IDF (word 1-2 grams) + logistic regression.

C (inverse regularisation strength) is tuned on validation macro-F1; the test set
is only scored after the model is frozen.
Outputs: models/tfidf.joblib, report/predictions/tfidf.csv, report/tables/baseline_c_search.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, load_labels, load_split, log_result, path, seed_everything  # noqa: E402
from src.metrics import per_class_f1, summary  # noqa: E402

MODEL_NAME = "tfidf-logreg"


def make_pipeline(C: float, cfg: dict, seed: int) -> Pipeline:
    b = cfg["baseline"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=tuple(b["ngram_range"]), min_df=b["min_df"],
                                  sublinear_tf=b["sublinear_tf"], lowercase=True)),
        ("clf", LogisticRegression(C=C, class_weight=b["class_weight"], max_iter=b["max_iter"],
                                   random_state=seed)),
    ])


def main() -> None:
    cfg = load_config()
    seed = seed_everything()
    labels = load_labels()
    train, val, test = load_split("train"), load_split("validation"), load_split("test")
    print(f"[baseline] train {len(train):,} | validation {len(val):,} | test {len(test):,}")

    # 1. tune C on validation
    rows = []
    for C in cfg["baseline"]["C_grid"]:
        t = time.perf_counter()
        pipe = make_pipeline(C, cfg, seed).fit(train.narrative, train.label)
        s = summary(val.label, pipe.predict(val.narrative), labels)
        rows.append({"C": C, **s, "fit_s": round(time.perf_counter() - t, 1)})
        print(f"  C={C:<6} val macro-F1 {s['macro_f1']:.4f}  acc {s['accuracy']:.4f}  ({rows[-1]['fit_s']}s)")
        log_result("baseline-tuning", MODEL_NAME, "validation", s, C=C)
    search = pd.DataFrame(rows)
    search.to_csv(path("tables_dir") / "baseline_c_search.csv", index=False)
    best_C = float(search.loc[search.macro_f1.idxmax(), "C"])
    print(f"[baseline] best C = {best_C} (validation)")

    # 2. refit with best C on train, freeze
    pipe = make_pipeline(best_C, cfg, seed).fit(train.narrative, train.label)
    vocab = len(pipe.named_steps["tfidf"].vocabulary_)
    models_dir = path("models_dir")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "labels": labels, "C": best_C,
                 "model_version": f"{MODEL_NAME}-C{best_C}"}, models_dir / "tfidf.joblib")
    print(f"[baseline] saved models/tfidf.joblib (vocabulary {vocab:,} n-grams)")

    # 3. test predictions + timing
    t = time.perf_counter()
    proba = pipe.predict_proba(test.narrative)
    batch_s = time.perf_counter() - t
    pred = pipe.classes_[proba.argmax(1)]
    # per-item latency: one complaint at a time (like an API call)
    lat = []
    for txt in test.narrative:
        t = time.perf_counter()
        pipe.predict_proba([txt])
        lat.append(time.perf_counter() - t)

    out = pd.DataFrame({"complaint_id": test.complaint_id, "y_true": test.label, "y_pred": pred,
                        "parse_ok": True, "latency_s": lat})
    pred_dir = ROOT / "report" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(pred_dir / "tfidf.csv", index=False)

    s = summary(test.label, pred, labels)
    s["batch_s_per_1000"] = batch_s / len(test) * 1000
    import json, platform
    (pred_dir / "tfidf_timing.json").write_text(json.dumps({
        "device": f"cpu ({platform.processor() or platform.machine()}, 1 process)",
        "batch_s_per_1000": s["batch_s_per_1000"],
        "single_median_s": float(np.median(lat)), "single_p95_s": float(np.quantile(lat, 0.95))}, indent=2))
    s["median_latency_s"] = float(np.median(lat))
    log_result("baseline", MODEL_NAME, "test", s, C=best_C)
    print(f"\n[baseline] TEST macro-F1 {s['macro_f1']:.4f} | accuracy {s['accuracy']:.4f}")
    print(f"[baseline] inference: {s['batch_s_per_1000']:.3f}s per 1,000 (batch), "
          f"median {s['median_latency_s'] * 1000:.2f} ms per single complaint")
    print("[baseline] per-class F1 (test):")
    for l, f in per_class_f1(test.label, pred, labels).items():
        print(f"  {f:.3f}  {l}")


if __name__ == "__main__":
    main()
