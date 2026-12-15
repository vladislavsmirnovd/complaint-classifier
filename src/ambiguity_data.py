"""Build the "one category or two?" dataset.

A complaint is *ambiguous* when two issue categories are defensible for it, and *clear*
when one is obviously right. Three sources, all labelled without looking at any model:

1. gold   — 300 random test complaints relabelled blind (report/tables/gold_labels.csv).
2. gold2  — 600 more random complaints relabelled blind with the same rules
            (report/tables/gold2_labels.csv): 300 from validation, 300 from test.
3. natural — the same complaint text filed by consumers under two different categories
            (exact duplicates after masking numbers). Real human disagreement; all ambiguous.
            One text per group, groups with any copy in the training split are dropped.

Splits:
  dev  = gold2 validation items  (used to tune thresholds and the prompt)
  test = gold + gold2 test items + natural  (scored once)

Output: data/splits/ambiguity_set.parquet (with texts, small enough to commit) and
report/tables/ambiguity_set.csv (ids and labels only).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, load_split, path  # noqa: E402
from src.gold_eval import CODES  # noqa: E402

OUT = path("splits_dir") / "ambiguity_set.parquet"


def norm(s: pd.Series) -> pd.Series:
    return (s.str.lower().str.replace(r"x{2,}|\{\$[\d.,]+\}|\d+", " ", regex=True)
             .str.replace(r"\W+", " ", regex=True).str.strip())


GOLD2_SEED = 7  # see CHANGELOG 1.2.0: the draw was made with seed 7, kept so the labels stay valid


def gold2_sample() -> pd.DataFrame:
    """The 600 complaints of the second relabelled set: 300 validation + 300 test
    (test excludes the first gold set), shuffled so the annotator cannot tell the split."""
    gold = set(pd.read_csv(path("tables_dir") / "gold_ids.csv").complaint_id)
    v = load_split("validation").reset_index()
    t = load_split("test").reset_index()
    t = t[~t.complaint_id.isin(gold)]
    s = pd.concat([v.sample(300, random_state=GOLD2_SEED).assign(split="validation"),
                   t.sample(300, random_state=GOLD2_SEED).assign(split="test")])
    s = s.sample(frac=1, random_state=GOLD2_SEED)[["complaint_id", "split"]].reset_index(drop=True)
    s.index.name = "idx"
    return s


def gold_sets() -> pd.DataFrame:
    t = path("tables_dir")
    g1 = pd.read_csv(t / "gold_labels.csv")
    g1["complaint_id"] = pd.read_csv(t / "gold_ids.csv").complaint_id.values
    g1["alt"] = g1.note.str.extract(r"\(([A-Z]+)\)\s*$")[0]
    g1 = g1.assign(source="gold", split="test")
    g2 = pd.read_csv(t / "gold2_labels.csv")
    ids2 = pd.read_csv(t / "gold2_ids.csv")
    # the saved IDs must be exactly what the sampling code draws (reproducibility check)
    assert ids2.drop(columns="idx").equals(gold2_sample().reset_index(drop=True)), "gold2_ids.csv drifted"
    g2["complaint_id"] = ids2.complaint_id.values
    g2["split"] = ids2.split.map({"validation": "dev", "test": "test"}).values
    g2["source"] = "gold2"
    g = pd.concat([g1, g2])[["complaint_id", "source", "split", "gold", "alt", "clarity", "note"]]
    g["gold"], g["alt"] = g.gold.map(CODES), g.alt.map(CODES)
    texts = pd.concat([load_split("validation"), load_split("test")]).set_index("complaint_id")
    g["narrative"] = texts.loc[g.complaint_id, "narrative"].values
    g["consumer_label"] = texts.loc[g.complaint_id, "label"].values
    return g


def natural_doubles(exclude_ids: set[int]) -> pd.DataFrame:
    df = pd.read_parquet(path("processed"))
    train = set(pd.read_csv(path("splits_dir") / "train_ids.csv").complaint_id)
    df["norm"] = norm(df.narrative)
    rows = []
    for key, grp in df.groupby("norm"):
        if grp.label.nunique() < 2 or grp.complaint_id.isin(train | exclude_ids).any():
            continue
        vc = grp.label.value_counts()
        first = grp.sort_values("complaint_id").iloc[0]
        rows.append({"complaint_id": int(first.complaint_id), "source": "natural", "split": "test",
                     "gold": vc.index[0], "alt": vc.index[1], "clarity": "ambiguous",
                     "note": f"{len(grp)} copies filed under {len(vc)} categories",
                     "narrative": first.narrative, "consumer_label": first.label,
                     "prefix": key[:50]})
    nat = pd.DataFrame(rows)
    # near-identical template letters: keep one per opening
    return nat.drop_duplicates("prefix").drop(columns="prefix")


def main() -> None:
    g = gold_sets()
    dev_ids = set(g.loc[g.split == "dev", "complaint_id"])
    nat = natural_doubles(dev_ids)
    nat = nat[~nat.complaint_id.isin(g.complaint_id)]
    out = pd.concat([g, nat], ignore_index=True)
    out["ambiguous"] = out.clarity.eq("ambiguous")
    out.to_parquet(OUT, index=False)
    out.drop(columns="narrative").to_csv(path("tables_dir") / "ambiguity_set.csv", index=False)
    # labelled demo file for the web page (test complaints only, realistic mix)
    demo = out[(out.split == "test") & (out.source != "natural")].sample(120, random_state=load_config()["random_seed"])
    pd.DataFrame({"text": demo.narrative.values, "label": demo.gold.values,
                  "label2": demo.alt.where(demo.ambiguous, "").fillna("").values}).to_csv(
        ROOT / "src" / "api" / "static" / "demo.csv", index=False)
    print(out.groupby(["split", "source", "clarity"]).size().to_string())
    print(f"[amb] total {len(out)}: {out.ambiguous.sum()} ambiguous, {(~out.ambiguous).sum()} clear -> {OUT}")


if __name__ == "__main__":
    main()
