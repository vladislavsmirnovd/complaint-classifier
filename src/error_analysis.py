"""Stage 4 — error analysis: how much of the remaining error is label noise?

Step 1 (automatic): take the best model (report/tables/comparison.csv), find its two
most confused label pairs (A<->B counted in both directions), and sample 50 of its
errors from those pairs -> report/tables/error_samples.csv.

Step 2 (human): read each complaint and fill report/tables/error_annotations.csv with
one verdict per complaint:
  model_error   the text clearly fits the consumer's label; the model is wrong
  ambiguous     the text fits both labels about equally (several problems, vague text)
  wrong_label   the text clearly fits the model's label better; the consumer picked
                the wrong issue (label noise)

Step 3 (automatic, when annotations exist): shares of each verdict with 95% Wilson
intervals and the implied ceiling for accuracy on these pairs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, load_labels, load_split, path  # noqa: E402
from src.evaluate import SHORT  # noqa: E402

VERDICTS = ("model_error", "ambiguous", "wrong_label")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n (better than ±1.96·se for small n)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# Near-identical "credit repair" dispute letters (late payment entries, 15 USC 1666/1681e/1681i).
TEMPLATE_RE = (r"15 U\.?S\.?C\.?\s*(?:1666|1681e|1681i)"
               r"|late payment (?:entries|remarks|notations|records) (?:on|reported|in)")


def templated_letters(cfg: dict, tables: Path) -> None:
    """Share of templated letters per split, their labels, and every model's accuracy on them."""
    rows = []
    for name in ("train", "validation", cfg["llm"]["eval_split"]):
        df = load_split(name)
        m = df.narrative.str.contains(TEMPLATE_RE, case=False, regex=True)
        top = df[m].label.map(SHORT).value_counts(normalize=True).head(3)
        rows.append({"split": name, "n": len(df), "templated": int(m.sum()), "share": m.mean(),
                     "top_labels": "; ".join(f"{k} {v:.0%}" for k, v in top.items())})
    splits = pd.DataFrame(rows)
    splits.to_csv(tables / "templated_letters_by_split.csv", index=False)
    print("\n[templates] near-identical credit-report dispute letters:")
    print(splits.round(3).to_string(index=False))

    test = load_split(cfg["llm"]["eval_split"])
    is_t = test.narrative.str.contains(TEMPLATE_RE, case=False, regex=True).values
    acc = []
    for mdl in cfg["evaluation"]["models"]:
        f = ROOT / "report" / "predictions" / f"{mdl['file']}.csv"
        if not f.exists():
            continue
        pr = test[["complaint_id", "label"]].merge(pd.read_csv(f)[["complaint_id", "y_pred"]], on="complaint_id")
        ok = (pr.label == pr.y_pred).values
        acc.append({"model": mdl["name"], "acc_templated": ok[is_t].mean(), "acc_rest": ok[~is_t].mean()})
    acc = pd.DataFrame(acc)
    acc.to_csv(tables / "templated_letters_accuracy.csv", index=False)
    print(acc.round(3).to_string(index=False))


def main() -> None:
    cfg = load_config()
    labels = load_labels()
    tables = path("tables_dir")
    templated_letters(cfg, tables)
    comp = pd.read_csv(tables / "comparison.csv")
    best = comp.iloc[0]
    file = next(m["file"] for m in cfg["evaluation"]["models"] if m["name"] == best["model"])
    pred = pd.read_csv(ROOT / "report" / "predictions" / f"{file}.csv")
    test = load_split(cfg["llm"]["eval_split"])
    df = test.merge(pred[["complaint_id", "y_pred"]], on="complaint_id")
    err = df[df.label != df.y_pred]
    print(f"[errors] best model: {best['model']} — {len(err)} errors of {len(df)} ({len(err) / len(df):.1%})")

    # most confused unordered pairs
    pairs = (err.assign(pair=lambda d: [tuple(sorted(p)) for p in zip(d.label, d.y_pred)])
                .groupby("pair").size().sort_values(ascending=False))
    print("[errors] most confused pairs (both directions):")
    for p, n in pairs.head(5).items():
        print(f"  {n:4d}  {SHORT.get(p[0], p[0])} <-> {SHORT.get(p[1], p[1])}")
    top2 = list(pairs.index[:2])

    n_total = cfg["evaluation"]["n_error_samples"]
    samples_path = tables / "error_samples.csv"
    stale = samples_path.exists() and pd.read_csv(samples_path)["model"].iloc[0] != best["model"]
    if stale:
        print(f"[errors] best model changed -> redrawing samples (old file kept as error_samples_prev.csv)")
        samples_path.rename(tables / "error_samples_prev.csv")
    if not samples_path.exists():
        parts = []
        for k, p in enumerate(top2):
            pool = err[[tuple(sorted(x)) == p for x in zip(err.label, err.y_pred)]]
            n = n_total // 2 + (n_total % 2 if k == 0 else 0)
            parts.append(pool.sample(n=min(n, len(pool)), random_state=cfg["random_seed"]))
        s = pd.concat(parts)
        s = s.assign(pair=[f"{SHORT[a]} <-> {SHORT[b]}" for a, b in (sorted(x) for x in zip(s.label, s.y_pred))])
        s.insert(0, "model", best["model"])
        s[["model", "complaint_id", "pair", "label", "y_pred", "sub_issue", "narrative"]].rename(
            columns={"label": "consumer_label", "y_pred": "model_label"}).to_csv(samples_path, index=False)
        print(f"[errors] wrote {len(s)} samples to {samples_path} — annotate them in error_annotations.csv")
    else:
        print(f"[errors] {samples_path.name} exists (fixed sample, not redrawn)")

    ann_path = tables / "error_annotations.csv"
    if not ann_path.exists():
        print("[errors] no annotations yet — skipping noise estimate")
        return
    ann = pd.read_csv(ann_path)
    assert set(ann.verdict) <= set(VERDICTS), f"verdicts must be in {VERDICTS}"
    n = len(ann)
    rows = []
    for v in VERDICTS:
        k = int((ann.verdict == v).sum())
        lo, hi = wilson(k, n)
        rows.append({"verdict": v, "count": k, "share": k / n, "ci_low": lo, "ci_high": hi})
    shares = pd.DataFrame(rows)
    by_pair = pd.crosstab(ann.pair, ann.verdict)
    shares.to_csv(tables / "error_noise_shares.csv", index=False)
    by_pair.to_csv(tables / "error_noise_by_pair.csv")
    print(shares.round(3).to_string(index=False))
    print(by_pair.to_string())

    # what it means for the ceiling
    err_rate = 1 - best["accuracy"]
    wl, amb = shares.set_index("verdict").loc[["wrong_label", "ambiguous"], "share"]
    print(f"\n[errors] error rate {err_rate:.1%}. If the sampled pairs are representative, "
          f"{wl:.0%} of errors are wrong consumer labels and {amb:.0%} ambiguous: "
          f"~{(wl + amb) * err_rate:.1%} of all test items cannot be 'fixed' by a better model "
          f"-> accuracy ceiling ~{1 - (wl + amb) * err_rate:.1%} against these labels.")


if __name__ == "__main__":
    main()
