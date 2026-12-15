"""One category or two? Evaluate ambiguity detection on the ambiguity set.

Each system returns a set of 1 or 2 categories for a complaint. Two categories mean
"this complaint is ambiguous: route it with both, or send it to a person".

Systems
  - single label        : ensemble top-1, never ambiguous (the baseline every classifier is)
  - <model> + threshold : ambiguous when p2 / p1 >= tau (second-best category almost as
                          likely as the best); tau tuned on dev for binary macro-F1.
                          Models: TF-IDF, LoRA, LoRA + TF-IDF ensemble.
  - LLM hard answer     : Llama-3.1-8B decides "one" or "two", then names the categories
  - LLM p(two)          : the same call, but the probability of the token "two" (from
                          logprobs) is thresholded, tau tuned on dev
  - stacked             : logistic regression on dev over ensemble confidence features and
                          the LLM's p(two); categories from the ensemble's top-2

Metrics (test; dev only for tuning)
  ambiguity detection : precision / recall / F1 for "ambiguous", binary macro-F1
  categories          : primary accuracy, set exact match (predicted set == true set),
                        set covers gold, average set size
Splits are reported for the random relabelled complaints (realistic mix, ~40% ambiguous)
and for the "natural" consumer double-filings (all ambiguous: recall only).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ambiguity_data import OUT as SET_PATH  # noqa: E402
from src.common import ROOT, load_config, load_labels, log_result, path  # noqa: E402

PRED = ROOT / "report" / "predictions"
PROBS = PRED / "ambiguity_probs.csv"
LLM_FILE = PRED / "ambiguity_llm_llama3.1-8b__ambiguity_v2.csv"
NONE = "None"


def model_probs(df: pd.DataFrame, labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """TF-IDF and LoRA class probabilities for every complaint in the set (cached)."""
    if PROBS.exists():
        c = pd.read_csv(PROBS).set_index("complaint_id").loc[df.complaint_id]
        return c[[f"tfidf::{l}" for l in labels]].values, c[[f"lora::{l}" for l in labels]].values
    import joblib
    pipe = joblib.load(path("models_dir") / "tfidf.joblib")["pipeline"]
    pt = pipe.predict_proba(df.narrative)[:, [list(pipe.classes_).index(l) for l in labels]]
    cached = pd.concat([pd.read_csv(PRED / f"lora_probs_{s}.csv") for s in ("validation", "test")])
    cached = cached.drop_duplicates("complaint_id").set_index("complaint_id")
    pl = np.zeros_like(pt)
    have = df.complaint_id.isin(cached.index).values
    pl[have] = cached.loc[df.complaint_id[have], labels].values
    if (~have).any():
        from src.api.predictor import LoraPredictor
        lp = LoraPredictor()
        res = lp.predict(df.narrative[~have].tolist())
        pl[~have] = np.array([[p[l] for l in labels] for _, p in res])
    out = pd.DataFrame({"complaint_id": df.complaint_id.values})
    for j, l in enumerate(labels):
        out[f"tfidf::{l}"], out[f"lora::{l}"] = pt[:, j], pl[:, j]
    out.to_csv(PROBS, index=False)
    return pt, pl


def ensemble_probs(pt: np.ndarray, pl: np.ndarray, labels: list[str]) -> np.ndarray:
    prm = json.loads((ROOT / "report" / "tables" / "ensemble_params.json").read_text())
    w, b = prm["w_lora"], np.array([prm["bias"][l] for l in labels])
    s = w * np.log(pl + 1e-9) + (1 - w) * np.log(pt + 1e-9) + b
    p = np.exp(s - s.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def top2(P: np.ndarray, L: np.ndarray):
    o = np.argsort(-P, 1)
    p1, p2 = P[np.arange(len(P)), o[:, 0]], P[np.arange(len(P)), o[:, 1]]
    return L[o[:, 0]], L[o[:, 1]], p1, p2


def tune_tau(ratio: np.ndarray, y: np.ndarray) -> float:
    grid = np.round(np.arange(0.02, 1.0, 0.01), 2)
    return float(max(grid, key=lambda t: f1_score(y, ratio >= t, average="macro")))


def score(df: pd.DataFrame, prim, sec, amb) -> dict:
    """sec: secondary label or None per row; amb: bool predicted ambiguous."""
    y = df.ambiguous.values
    gold, alt = df.gold.values, df.alt.fillna("").values
    pred_sets = [{p} | ({s} if a and s else set()) for p, s, a in zip(prim, sec, amb)]
    true_sets = [{g} | ({a} if t else set()) for g, a, t in zip(gold, alt, y)]
    tp = int((amb & y).sum())
    prec = tp / max(int(amb.sum()), 1)
    rec = tp / max(int(y.sum()), 1)
    return {
        "n": len(df), "share_ambiguous_true": y.mean(), "share_flagged": amb.mean(),
        "amb_precision": prec, "amb_recall": rec,
        "amb_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "binary_macro_f1": f1_score(y, amb, average="macro") if y.min() != y.max() else np.nan,
        "primary_acc": float(np.mean(np.asarray(prim) == gold)),
        "set_exact": float(np.mean([p == t for p, t in zip(pred_sets, true_sets)])),
        "set_covers_gold": float(np.mean([g in p for g, p in zip(gold, pred_sets)])),
        "avg_set_size": float(np.mean([len(p) for p in pred_sets])),
    }


def bootstrap_ci(df, prim, sec, amb, key, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    prim, sec, amb = np.asarray(prim, dtype=object), np.asarray(sec, dtype=object), np.asarray(amb)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(df), len(df))
        vals.append(score(df.iloc[i], prim[i], sec[i], amb[i])[key])
    return np.nanpercentile(vals, [2.5, 97.5])


def paired_diff(y, amb_a, amb_b, n=2000, seed=42):
    """Bootstrap of binary macro-F1(a) - macro-F1(b) on the same items; returns diff, CI, p."""
    rng = np.random.default_rng(seed)
    y, a, b = np.asarray(y), np.asarray(amb_a), np.asarray(amb_b)
    base = f1_score(y, a, average="macro") - f1_score(y, b, average="macro")
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(f1_score(y[i], a[i], average="macro") - f1_score(y[i], b[i], average="macro"))
    d = np.array(d)
    return base, np.percentile(d, [2.5, 97.5]), float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def main() -> None:
    cfg, labels = load_config(), load_labels()
    L = np.array(labels)
    df = pd.read_parquet(SET_PATH).reset_index(drop=True)
    pt, pl = model_probs(df, labels)
    pe = ensemble_probs(pt, pl, labels)
    dev = (df.split == "dev").values

    systems, params = {}, {}
    e1, e2, ep1, ep2 = top2(pe, L)
    systems["Single label (ensemble top-1)"] = (e1, np.array([None] * len(df)), np.zeros(len(df), bool))
    for name, P in [("TF-IDF", pt), ("LoRA", pl), ("Ensemble", pe)]:
        a1, a2, p1, p2 = top2(P, L)
        ratio = p2 / p1
        tau = tune_tau(ratio[dev], df.ambiguous.values[dev])
        params[name] = tau
        systems[f"{name} + threshold (tau={tau:.2f})"] = (a1, a2, ratio >= tau)

    t1, _, tp1, tp2 = top2(pt, L)
    l1, _, lp1, lp2 = top2(pl, L)
    feats = [ep1, ep2 / ep1, -(pe * np.log(pe + 1e-12)).sum(1), tp2 / tp1, lp2 / lp1,
             (t1 != l1).astype(float), np.log(df.narrative.str.len().values)]
    stack_name = "Stacked: ensemble confidence features"
    if LLM_FILE.exists():
        llm = pd.read_csv(LLM_FILE, keep_default_na=False, na_values=[""])
        llm = llm.set_index("complaint_id").reindex(df.complaint_id)
        lp = np.where(llm.primary.notna(), llm.primary, e1).astype(object)
        ls = llm.secondary.fillna(NONE).values
        hard = ls != NONE
        p2 = llm.p_two.fillna(0.0).values
        # second category when flagged: the LLM's own, else the ensemble's best other label
        order = np.argsort(-pe, 1)
        ens_other = np.array([next(L[j] for j in order[i] if L[j] != lp[i]) for i in range(len(df))])
        sec = np.where(hard, ls, ens_other)
        systems["LLM Llama-3.1-8B, hard one/two answer"] = (lp, np.where(hard, ls, None), hard)
        tau = tune_tau(p2[dev], df.ambiguous.values[dev])
        params["LLM p(two)"] = tau
        systems[f"LLM Llama-3.1-8B, p(two) + threshold (tau={tau:.2f})"] = (lp, sec, p2 >= tau)
        feats += [p2, (lp == e1).astype(float)]
        stack_name = "Stacked: ensemble confidence + LLM p(two)"
    X = np.column_stack(feats)
    mu, sd = X[dev].mean(0), X[dev].std(0) + 1e-9
    lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit((X[dev] - mu) / sd, df.ambiguous[dev])
    p_amb = lr.predict_proba((X - mu) / sd)[:, 1]
    cut = tune_tau(p_amb[dev], df.ambiguous.values[dev])
    params["stacked_cut"] = cut
    systems[stack_name] = (e1, e2, p_amb >= cut)

    rows = []
    subsets = {"test: random relabelled (600)": (df.split == "test") & (df.source != "natural"),
               "test: natural double-filings (106)": df.source == "natural",
               "dev (300, used for tuning)": df.split == "dev"}
    for sub, m in subsets.items():
        m = m.values
        for name, (prim, sec, amb) in systems.items():
            r = {"subset": sub, "system": name, **score(df[m], prim[m], sec[m], amb[m])}
            if sub.startswith("test: random"):
                lo, hi = bootstrap_ci(df[m], prim[m], sec[m], amb[m], "binary_macro_f1")
                r["binary_macro_f1_ci"] = f"[{lo:.3f}, {hi:.3f}]"
                lo, hi = bootstrap_ci(df[m], prim[m], sec[m], amb[m], "set_exact")
                r["set_exact_ci"] = f"[{lo:.3f}, {hi:.3f}]"
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(path("tables_dir") / "ambiguity_eval.csv", index=False)
    (path("tables_dir") / "ambiguity_params.json").write_text(json.dumps(
        {"rule": "ambiguous when p(second) / p(first) >= tau", "tau": params}, indent=2))
    # thresholds the API uses, keyed by backend name
    (ROOT / "src" / "api" / "ambiguity_params.json").write_text(json.dumps(
        {"tfidf": params["TF-IDF"], "lora": params["LoRA"], "ensemble": params["Ensemble"]}, indent=2))

    pd.set_option("display.width", 250)
    cols = ["system", "share_flagged", "amb_precision", "amb_recall", "amb_f1", "binary_macro_f1",
            "primary_acc", "set_exact", "set_covers_gold", "avg_set_size"]
    for sub in subsets:
        print(f"\n== {sub}")
        print(out[out.subset == sub][cols].round(3).to_string(index=False))
    m = ((df.split == "test") & (df.source != "natural")).values
    ens = next(k for k in systems if k.startswith("Ensemble"))
    tests = []
    for other in [k for k in systems if k.startswith(("LLM", "Stacked", "LoRA", "TF-IDF"))]:
        diff, (lo, hi), pv = paired_diff(df.ambiguous.values[m], systems[other][2][m], systems[ens][2][m])
        tests.append({"system": other, "vs": ens, "diff_binary_macro_f1": round(diff, 4),
                      "ci": f"[{lo:+.3f}, {hi:+.3f}]", "p": round(pv, 4)})
    tests = pd.DataFrame(tests)
    tests.to_csv(path("tables_dir") / "ambiguity_paired.csv", index=False)
    print("\n== paired bootstrap on test (600), binary macro-F1 vs the ensemble threshold")
    print(tests.to_string(index=False))
    best = out[out.subset.str.startswith("test: random")].sort_values("binary_macro_f1").iloc[-1]
    log_result("ambiguity", best.system, "ambiguity test (600)",
               {k: float(best[k]) for k in ("binary_macro_f1", "amb_f1", "set_exact", "primary_acc")})


if __name__ == "__main__":
    main()
