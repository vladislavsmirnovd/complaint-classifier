"""Evaluate against a blind "gold" relabelling of 300 test complaints.

The consumer picks the issue when filing, so the official labels are noisy. 300 random
test complaints (seed 42) were relabelled from the text alone, without seeing the
consumer label or any model prediction, following prompts/gold_guidelines.md.
Each item has a gold label, a clarity flag (clear / ambiguous) and, for ambiguous items,
the defensible alternative in parentheses in the note.

Outputs report/tables/gold_eval.csv with, for the consumer labels and every model:
  - accuracy and macro-F1 against gold (all 300, and the "clear" items only),
  - lenient accuracy: the gold label or, for ambiguous items, the noted alternative,
  - accuracy against the consumer labels on the same 300 items, for comparison.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, load_labels, load_split, path  # noqa: E402
from src.error_analysis import wilson  # noqa: E402
from src.metrics import macro_f1  # noqa: E402
import numpy as np  # noqa: E402

CODES = {"P": "Problem with a purchase shown on your statement",
         "OF": "Other features, terms, or problems",
         "F": "Fees or interest",
         "G": "Getting a credit card",
         "PAY": "Problem when making payments",
         "INV": "Problem with a company's investigation into an existing problem",
         "C": "Closing your account",
         "A": "Advertising and marketing, including promotional offers",
         "O": "Other"}


def main() -> None:
    cfg, labels = load_config(), load_labels()
    tables = path("tables_dir")
    ids = pd.read_csv(tables / "gold_ids.csv")
    g = pd.read_csv(tables / "gold_labels.csv")
    assert len(g) == len(ids) and (g.idx.values == range(len(g))).all()
    g["complaint_id"] = ids.complaint_id.values
    g["gold"] = g.gold.map(CODES)
    alt = g.note.str.extract(r"\(([A-Z]+)\)\s*$")[0]
    g["alt"] = alt.map(CODES)
    test = load_split(cfg["llm"]["eval_split"]).reset_index()[["complaint_id", "label"]]
    g = g.merge(test, on="complaint_id", how="left")
    assert g.label.notna().all()

    systems = {"Consumer label (official)": g.label.values}
    for m in cfg["evaluation"]["models"]:
        f = ROOT / "report" / "predictions" / f"{m['file']}.csv"
        if f.exists():
            p = pd.read_csv(f)[["complaint_id", "y_pred"]]
            systems[m["name"]] = g[["complaint_id"]].merge(p, on="complaint_id", how="left").y_pred.values

    clear = (g.clarity == "clear").values
    rows = []
    for name, pred in systems.items():
        ok = pred == g.gold.values
        lenient = ok | ((g.clarity == "ambiguous").values & (pred == g.alt.values))
        lo, hi = wilson(int(ok.sum()), len(ok))
        # paired bootstrap: accuracy vs gold minus the consumer labels' accuracy vs gold
        rng = np.random.default_rng(cfg["random_seed"])
        base_ok = systems["Consumer label (official)"] == g.gold.values
        diffs = [(ok[i].mean() - base_ok[i].mean()) for i in rng.integers(0, len(ok), (1000, len(ok)))]
        rows.append({
            "system": name,
            "acc_vs_gold": ok.mean(), "acc_ci_low": lo, "acc_ci_high": hi,
            "diff_vs_consumer": ok.mean() - base_ok.mean(),
            "diff_ci_low": float(np.percentile(diffs, 2.5)), "diff_ci_high": float(np.percentile(diffs, 97.5)),
            "macro_f1_vs_gold": macro_f1(g.gold.values, pred, labels),
            "acc_vs_gold_clear_only": ok[clear].mean(),
            "lenient_acc_vs_gold": lenient.mean(),
            "acc_vs_consumer_label": (pred == g.label.values).mean(),
        })
    out = pd.DataFrame(rows)
    out.to_csv(tables / "gold_eval.csv", index=False)

    n_clear = int(clear.sum())
    print(f"[gold] 300 complaints: {n_clear} clear, {300 - n_clear} ambiguous")
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))

    # where consumers and gold disagree
    dis = pd.crosstab(g.gold.str[:28], g.label.str[:28])
    dis.to_csv(tables / "gold_vs_consumer_crosstab.csv")


if __name__ == "__main__":
    main()
