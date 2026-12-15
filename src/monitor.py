"""Stage 5 — monthly spike monitoring per issue.

Series (monthly complaint counts per label):
  cfpb_labels   all filtered complaints with narrative, label chosen by the consumer
  model         the same complaints, label predicted by the model from the narrative
  all_complaints (control) every credit card complaint incl. those without narrative,
                CFPB labels, from the live export: separates real volume changes from
                changes in how many narratives the CFPB published.

Two detectors, both flag only upward spikes:
  1. trailing z-score: z = (count - mean of previous 12 months) / std of previous 12 months;
     flag if z > 3.
  2. STL: decompose the series into trend + seasonal + residual (robust LOESS, period 12);
     flag if the residual is > 3 robust standard deviations (1.4826 * MAD) above its median.

Outputs: report/figures/monitoring_small_multiples.png, monitoring_all_complaints.png,
         report/tables/monitoring_flags.csv, monitoring_monthly_counts.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, load_labels, path  # noqa: E402
from src.evaluate import SHORT  # noqa: E402


def model_predictions(df: pd.DataFrame, backend: str) -> pd.Series:
    """Predict every narrative once and cache it (LoRA on 200k texts takes a while)."""
    cache = path("processed").parent / f"monitor_predictions_{backend}.parquet"
    if cache.exists():
        c = pd.read_parquet(cache)
        if len(c) == len(df) and (c.complaint_id.values == df.complaint_id.values).all():
            print(f"[monitor] using cached predictions {cache.name}")
            return pd.Series(c.pred.values, index=df.index)
    from src.api.predictor import load_predictor
    pred = load_predictor(backend)
    print(f"[monitor] predicting {len(df):,} narratives with {pred.model_version}")
    out = []
    step = 2000
    for i in range(0, len(df), step):
        out += [lbl for lbl, _ in pred.predict(df.narrative.iloc[i:i + step].tolist())]
        if (i // step) % 10 == 0:
            print(f"  {i + step:,}/{len(df):,}", flush=True)
    pd.DataFrame({"complaint_id": df.complaint_id.values, "pred": out}).to_parquet(cache, index=False)
    return pd.Series(out, index=df.index)


def all_complaints_counts(cfg: dict, labels: list[str]) -> pd.DataFrame | None:
    csv = path("current_csv")
    if not csv.exists():
        print("[monitor] live export not found (python data/download.py --current) — control series skipped")
        return None
    import duckdb
    d = cfg["data"]
    q = """
        SELECT strftime(CAST("Date received" AS DATE), '%Y-%m') AS month, Issue AS issue, count(*) AS n
        FROM read_csv($csv, header=true, all_varchar=true, max_line_size=20000000)
        WHERE Product IN (SELECT unnest($products)) AND "Sub-product" IN (SELECT unnest($subs))
          AND CAST("Date received" AS DATE) >= CAST($start AS DATE)
        GROUP BY 1, 2"""
    c = duckdb.connect().execute(q, {"csv": str(csv), "products": d["products"],
                                     "subs": d["credit_card_sub_products"], "start": d["start_date"]}).df()
    c["issue"] = c["issue"].replace(d.get("issue_aliases") or {})
    c["label"] = np.where(c["issue"].isin(labels), c["issue"], d["other_label"])
    return c.pivot_table(index="month", columns="label", values="n", aggfunc="sum", fill_value=0)


def monthly(months: pd.Series, labels_s: pd.Series, labels: list[str], start: str, end: str) -> pd.DataFrame:
    idx = pd.period_range(start, end, freq="M").strftime("%Y-%m")
    t = pd.crosstab(months, labels_s)
    return t.reindex(index=idx, columns=labels, fill_value=0)


def detect(counts: pd.DataFrame, source: str, m: dict) -> pd.DataFrame:
    rows = []
    w, zt = m["trailing_months"], m["z_threshold"]
    for lbl in counts.columns:
        s = counts[lbl].astype(float)
        mean = s.shift(1).rolling(w, min_periods=w).mean()
        std = s.shift(1).rolling(w, min_periods=w).std()
        z = (s - mean) / std.replace(0, np.nan)
        for month in s.index[z > zt]:
            rows.append({"month": month, "issue": lbl, "source": source, "method": "trailing z-score",
                         "count": int(s[month]), "baseline": round(mean[month], 1),
                         "z_score": round(z[month], 2)})
        stl = STL(s.values, period=m["stl_period"], robust=True).fit()
        resid = stl.resid
        mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
        rz = (resid - np.median(resid)) / (mad if mad > 0 else np.nan)
        expected = stl.trend + stl.seasonal
        for i in np.where(rz > m["stl_resid_z"])[0]:
            rows.append({"month": s.index[i], "issue": lbl, "source": source, "method": "STL residual",
                         "count": int(s.iloc[i]), "baseline": round(float(expected[i]), 1),
                         "z_score": round(float(rz[i]), 2)})
    return pd.DataFrame(rows)


def small_multiples(series: dict[str, pd.DataFrame], flags: pd.DataFrame, labels, title, out, colors):
    fig, axes = plt.subplots(3, 3, figsize=(16, 10), sharex=True)
    for ax, lbl in zip(axes.ravel(), labels):
        for src, counts in series.items():
            x = pd.PeriodIndex(counts.index, freq="M").to_timestamp()
            ax.plot(x, counts[lbl], color=colors[src], lw=1.3, label=src)
            f = flags[(flags.source == src) & (flags.issue == lbl)] if len(flags) else flags
            for method, marker, size in (("trailing z-score", "^", 60), ("STL residual", "o", 90)):
                ff = f[f.method == method] if len(f) else f
                if len(ff):
                    fx = pd.PeriodIndex(ff.month, freq="M").to_timestamp()
                    ax.scatter(fx, ff["count"], marker=marker, s=size, facecolors="none" if marker == "o" else colors[src],
                               edgecolors=colors[src] if marker == "o" else "black", lw=1.2, zorder=5)
        ax.set_title(SHORT.get(lbl, lbl), fontsize=11)
        ax.grid(alpha=0.3)
    h, lab = axes[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], marker="^", ls="", color="gray", mec="black", label="z-score flag (>3σ vs trailing 12 m)"),
          plt.Line2D([], [], marker="o", ls="", mfc="none", mec="gray", ms=9, label="STL residual flag (>3 robust σ)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    m = cfg["monitoring"]
    labels = load_labels()
    tables, figs = path("tables_dir"), path("figures_dir")
    figs.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(path("processed")).sort_values("complaint_id").reset_index(drop=True)
    df["month"] = df.date_received.dt.strftime("%Y-%m")
    df = df[df.month <= m["end_month_narratives"]].reset_index(drop=True)
    df["pred"] = model_predictions(df, m["backend"])

    s_cfpb = monthly(df.month, df.label, labels, m["start_month"], m["end_month_narratives"])
    s_model = monthly(df.month, df.pred, labels, m["start_month"], m["end_month_narratives"])
    src_model = f"model ({m['backend']})"
    series = {"CFPB labels": s_cfpb, src_model: s_model}
    flags = pd.concat([detect(s_cfpb, "CFPB labels", m), detect(s_model, src_model, m)])

    all_c = all_complaints_counts(cfg, labels) if m.get("include_all_complaints") else None
    if all_c is not None:
        all_c = all_c.reindex(index=pd.period_range(m["start_month"], m["end_month_all"], freq="M").strftime("%Y-%m"),
                              columns=labels, fill_value=0)
        flags = pd.concat([flags, detect(all_c, "all complaints", m)])

    flags = flags.sort_values(["month", "issue", "source", "method"]).reset_index(drop=True)
    flags["issue_short"] = flags.issue.map(SHORT)
    flags.to_csv(tables / "monitoring_flags.csv", index=False)
    counts = pd.concat({k: v for k, v in {**series, **({"all complaints": all_c} if all_c is not None else {})}.items()},
                       axis=1)
    counts.to_csv(tables / "monitoring_monthly_counts.csv")

    colors = {"CFPB labels": "#1f77b4", src_model: "#ff7f0e", "all complaints": "#555555"}
    small_multiples(series, flags, labels,
                    "Monthly credit card complaints with narrative, per issue — consumer label vs model prediction",
                    figs / "monitoring_small_multiples.png", colors)
    if all_c is not None:
        small_multiples({"all complaints": all_c}, flags, labels,
                        "Control: ALL credit card complaints (with or without narrative), CFPB labels",
                        figs / "monitoring_all_complaints.png", colors)

    agree = (df.label == df.pred).mean()
    print(f"[monitor] {len(df):,} complaints, {s_cfpb.shape[0]} months; model agrees with consumer label on {agree:.1%}")
    summary = flags.groupby(["source", "method"]).size().unstack(fill_value=0)
    print(summary.to_string())
    pd.set_option("display.width", 200)

    # Alerts = what an analyst would actually be paged for: the operational series (model
    # predictions) flagged by BOTH detectors in the same month. Each alert says whether the
    # consumer-label series and the all-complaints control series flagged it too.
    piv = flags.pivot_table(index=["month", "issue", "source"], columns="method",
                            values="z_score", aggfunc="max")
    both = piv.dropna().reset_index()
    alerts = both[both.source == src_model].copy()
    keyset = lambda src: set(zip(both[both.source == src].month, both[both.source == src].issue))
    for src, col in [("CFPB labels", "also_cfpb_labels"), ("all complaints", "also_all_complaints")]:
        ks = keyset(src)
        alerts[col] = [(mo, i) in ks for mo, i in zip(alerts.month, alerts.issue)]
    zrow = flags[(flags.source == src_model) & (flags.method == "trailing z-score")].set_index(["month", "issue"])
    alerts["count"] = [zrow.loc[(mo, i), "count"] for mo, i in zip(alerts.month, alerts.issue)]
    alerts["baseline"] = [zrow.loc[(mo, i), "baseline"] for mo, i in zip(alerts.month, alerts.issue)]
    alerts["issue_short"] = alerts.issue.map(SHORT)
    alerts = alerts.rename(columns={"trailing z-score": "z_trailing", "STL residual": "z_stl"})
    alerts = alerts[["month", "issue_short", "count", "baseline", "z_trailing", "z_stl",
                     "also_cfpb_labels", "also_all_complaints"]]
    alerts.to_csv(tables / "monitoring_alerts.csv", index=False)
    n_points = s_model.size
    print(f"\n[monitor] raw flags on the model series: "
          f"{(flags.source == src_model).sum()} of {n_points} month×issue points; "
          f"confirmed by both detectors: {len(alerts)}")
    print(alerts.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
