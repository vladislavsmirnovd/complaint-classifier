"""Stage 4 — comparison of every model on the same test items.

Reads report/predictions/<file>.csv for each model in config.evaluation.models and
produces:
  report/tables/comparison.csv / comparison.md   main table
  report/tables/per_class_f1.csv                  per-class F1 for every model
  report/tables/paired_bootstrap.csv              best model vs baseline
  report/figures/f1_vs_cost.png                   macro-F1 against cost per 1,000
  report/figures/confusion_<model>.png            confusion matrices

Cost per 1,000 complaints = seconds needed for 1,000 complaints on the hardware the
model ran on x assumed hourly price of comparable cloud hardware (config.pricing) / 3600.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, load_labels, load_split, log_result, path  # noqa: E402
from src.metrics import (INVALID, bootstrap_ci, confusion, macro_f1, paired_bootstrap,  # noqa: E402
                         per_class_f1, summary)

PRED_DIR = ROOT / "report" / "predictions"
SHORT = {  # short label names for tables / plots
    "Problem with a purchase shown on your statement": "Purchase dispute",
    "Other features, terms, or problems": "Other features",
    "Fees or interest": "Fees/interest",
    "Getting a credit card": "Getting a card",
    "Problem when making payments": "Payments",
    "Problem with a company's investigation into an existing problem": "Investigation",
    "Closing your account": "Closing account",
    "Advertising and marketing, including promotional offers": "Advertising",
    "Other": "Other",
}


def timing(file: str, preds: pd.DataFrame) -> dict:
    """Seconds per 1,000 complaints (throughput) and single-item latency."""
    tf = PRED_DIR / f"{file}_timing.json"
    if tf.exists():  # models that measured batched throughput separately
        t = json.loads(tf.read_text())
        return {"s_per_1000": t["batch_s_per_1000"], "median_latency_s": t["single_median_s"],
                "p95_latency_s": t["single_p95_s"], "device": t.get("device", "")}
    lat = preds["latency_s"].dropna()  # sequential API-style calls: throughput = mean latency
    return {"s_per_1000": float(lat.mean() * 1000), "median_latency_s": float(lat.median()),
            "p95_latency_s": float(lat.quantile(0.95)), "device": "Apple M5 GPU (Ollama, 4-bit)"}


def main() -> None:
    cfg = load_config()
    ev, pricing = cfg["evaluation"], cfg["pricing"]
    labels = load_labels()
    split = cfg["llm"]["eval_split"]
    ref = load_split(split)[["complaint_id", "label"]]
    tables, figs = path("tables_dir"), path("figures_dir")
    figs.mkdir(parents=True, exist_ok=True)

    rows, per_class, preds_by_model = [], {}, {}
    for m in ev["models"]:
        f = PRED_DIR / f"{m['file']}.csv"
        if not f.exists():
            print(f"[eval] MISSING predictions for {m['name']} ({f.name}) — skipped")
            continue
        p = pd.read_csv(f)
        # identical test items for every model (Constitution §6)
        p = ref.merge(p, on="complaint_id", how="left", validate="one_to_one")
        assert (p["label"] == p["y_true"]).all(), f"label mismatch in {f.name}"
        p["y_pred"] = p["y_pred"].fillna(INVALID)  # a missing answer is a wrong answer
        y, yhat = p["label"].values, p["y_pred"].values
        preds_by_model[m["name"]] = yhat

        s = summary(y, yhat, labels)
        lo, hi = bootstrap_ci(y, yhat, labels, ev["bootstrap_resamples"], ev["ci"], cfg["random_seed"])
        t = timing(m["file"], p)
        price = pricing[f"{m['hardware']}_per_hour_usd"]
        cost = t["s_per_1000"] / 3600 * price
        rows.append({"model": m["name"], "family": m["family"], "n": s["n"],
                     "macro_f1": s["macro_f1"], "ci_low": lo, "ci_high": hi,
                     "accuracy": s["accuracy"], "parse_failure_rate": s["invalid_rate"],
                     "median_latency_s": t["median_latency_s"], "p95_latency_s": t["p95_latency_s"],
                     "s_per_1000": t["s_per_1000"], "hardware_price_usd_h": price,
                     "cost_per_1000_usd": cost, "measured_on": t["device"]})
        per_class[m["name"]] = per_class_f1(y, yhat, labels)
        log_result("eval", m["name"], split, {**s, "ci_low": lo, "ci_high": hi,
                                               "cost_per_1000_usd": cost})

        cm, cols = confusion(y, yhat, labels)
        fig, ax = plt.subplots(figsize=(8, 6.5))
        ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(cols)), [SHORT.get(c, "invalid") for c in cols], rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), [SHORT[l] for l in labels])
        ax.set_xlabel("predicted")
        ax.set_ylabel("consumer label")
        ax.set_title(f"{m['name']} — confusion matrix (test, row-normalised colour)")
        fig.tight_layout()
        fig.savefig(figs / f"confusion_{m['file']}.png", dpi=130)
        plt.close(fig)

    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    table.to_csv(tables / "comparison.csv", index=False)
    pc = pd.DataFrame(per_class).rename(index=SHORT)
    pc.to_csv(tables / "per_class_f1.csv")

    # paired bootstrap: every model vs the baseline, and the best vs the runner-up
    base = ev["baseline_model"]
    y_ref = ref["label"].values
    pairs = [(m, base) for m in table.model if m != base]
    if len(table) > 2 and table.iloc[1]["model"] != base:
        pairs.insert(0, (table.iloc[0]["model"], table.iloc[1]["model"]))
    pbs = []
    for a_, b_ in pairs:
        r = paired_bootstrap(y_ref, preds_by_model[a_], preds_by_model[b_], labels,
                             ev["bootstrap_resamples"], ev["ci"], cfg["random_seed"])
        pbs.append({"model_a": a_, "model_b": b_, **r})
    pb_table = pd.DataFrame(pbs)
    pb_table.to_csv(tables / "paired_bootstrap.csv", index=False)

    # secondary view: the two catch-all labels and Investigation merged into Other (7 classes).
    # Not the main metric — it shows how much of the error sits between overlapping categories.
    merge = {"Other features, terms, or problems": "Other",
             "Problem with a company's investigation into an existing problem": "Other"}
    y7 = pd.Series(y_ref).replace(merge).values
    labels7 = sorted(set(y7))
    view7 = pd.DataFrame([{"model": mn, "macro_f1_7": macro_f1(y7, pd.Series(pr).replace(merge).values, labels7),
                           "accuracy_7": float((pd.Series(pr).replace(merge).values == y7).mean())}
                          for mn, pr in preds_by_model.items()]).sort_values("macro_f1_7", ascending=False)
    view7.to_csv(tables / "comparison_7class.csv", index=False)

    # markdown table
    md = ["| Model | Macro-F1 [95% CI] | Accuracy | Parse failures | Median / p95 latency | Cost per 1,000 |",
          "|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lat = (f"{r.median_latency_s * 1000:.1f} ms / {r.p95_latency_s * 1000:.1f} ms"
               if r.median_latency_s < 0.1 else f"{r.median_latency_s:.2f} s / {r.p95_latency_s:.2f} s")
        md.append(f"| {r.model} | **{r.macro_f1:.3f}** [{r.ci_low:.3f}, {r.ci_high:.3f}] | {r.accuracy:.3f} | "
                  f"{r.parse_failure_rate:.1%} | {lat} | ${r.cost_per_1000_usd:.2g} |")
    md += ["", "Per-class F1:", "", pc.round(3).to_markdown()]
    md += ["", f"Paired bootstrap ({ev['bootstrap_resamples']} resamples), difference in macro-F1:", ""]
    md += [f"- {r.model_a} − {r.model_b}: {r.diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}], one-sided p = {r.p_value:.3f}"
           for r in pb_table.itertuples()]
    md += ["", "Secondary view — Other features and Investigation merged into Other (7 classes):", "",
           view7.round(3).to_markdown(index=False)]
    (tables / "comparison.md").write_text("\n".join(md) + "\n")

    # F1 vs cost chart
    colors = {"classic": "#1f77b4", "prompted LLM": "#d62728", "fine-tuned LLM": "#2ca02c", "ensemble": "#9467bd"}
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in table.itertuples():
        ax.errorbar(r.cost_per_1000_usd, r.macro_f1, yerr=[[r.macro_f1 - r.ci_low], [r.ci_high - r.macro_f1]],
                    fmt="o", color=colors[r.family], capsize=3, ms=8)
    # Labels: points that sit far apart get a label next to them; a tight cluster (the
    # prompted LLMs) gets its labels stacked to the left with thin leader lines.
    ymin, ymax = table.ci_low.min(), table.ci_high.max()
    gap = (ymax - ymin) * 0.07
    cluster = table[table.family == "prompted LLM"].sort_values("macro_f1", ascending=False)
    top = cluster.macro_f1.max() + gap * 1.5 if len(cluster) else 0
    for k, r in enumerate(cluster.itertuples()):
        ax.annotate(r.model, (r.cost_per_1000_usd, r.macro_f1),
                    xytext=(r.cost_per_1000_usd / 40, top - k * gap), fontsize=9, va="center", ha="right",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
    rest = table[table.family != "prompted LLM"]
    for r in rest.itertuples():
        # points at (almost) the same cost: higher one labelled above, lower one below
        twins = rest[(abs(np.log(rest.cost_per_1000_usd / r.cost_per_1000_usd)) < 0.05) & (rest.model != r.model)]
        dy = 4 if twins.empty else (8 if r.macro_f1 >= twins.macro_f1.max() else -14)
        ax.annotate(r.model, (r.cost_per_1000_usd, r.macro_f1), textcoords="offset points",
                    xytext=(8, dy), fontsize=9)
    ax.set_xscale("log")
    lo, hi = table.cost_per_1000_usd.min(), table.cost_per_1000_usd.max()
    ax.set_xlim(lo / 3, hi * 3)
    ax.set_xlabel("cost per 1,000 complaints, USD (log scale)")
    ax.set_ylabel("macro-F1 on test (95% bootstrap CI)")
    ax.set_title(f"Quality vs cost — {len(ref):,} test complaints (2025)")
    for fam, c in colors.items():
        ax.scatter([], [], color=c, label=fam)
    ax.legend(loc="upper center")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(figs / "f1_vs_cost.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(table[["model", "macro_f1", "ci_low", "ci_high", "accuracy", "parse_failure_rate",
                 "median_latency_s", "cost_per_1000_usd"]].round(4).to_string(index=False))
    print("\n[eval] paired bootstrap (macro-F1 difference):")
    print(pb_table.round(4).to_string(index=False))
    print("\n[eval] secondary view, 7 classes:")
    print(view7.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
