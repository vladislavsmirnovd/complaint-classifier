"""Stage 0 — data preparation.

1. Read the CFPB narratives archive (21 CSVs) with DuckDB; de-duplicate by Complaint ID.
2. List the exact Product / Sub-product values (spec: "list before filtering").
3. Filter: credit card products (no prepaid), received >= 2018-01-01, narrative >= 50 chars.
4. Labels: top-8 issues of the training period + "Other".
5. Splits by date: train (stratified sample), validation, test (natural mix),
   plus fixed subsets: test_subset (for slow LLMs) and prompt_dev (prompt wording).

Outputs: data/processed/credit_card.parquet, data/splits/*_ids.csv,
         report/tables/{product_values,labels,issues_by_year,split_sizes}.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, path, seed_everything  # noqa: E402


def read_archive(con: duckdb.DuckDBPyConnection) -> None:
    files = sorted(str(p) for p in path("narratives_dir").glob("*.csv"))
    if not files:
        sys.exit("No archive CSVs found. Run `make download` first.")
    print(f"[prep] reading {len(files)} archive CSVs")
    con.execute(
        f"""
        CREATE TABLE raw AS
        SELECT *, filename FROM read_csv({files!r}, header=true, all_varchar=true,
                                         max_line_size=20000000, filename=true)
        """
    )
    n_raw = con.execute("SELECT count(*) FROM raw").fetchone()[0]
    # The same complaint can appear in two exports: keep the newest file's copy.
    con.execute(
        """
        CREATE TABLE allc AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, row_number() OVER (PARTITION BY "Complaint ID" ORDER BY filename DESC) rn
            FROM raw) WHERE rn = 1
        """
    )
    n = con.execute("SELECT count(*) FROM allc").fetchone()[0]
    print(f"[prep] rows: {n_raw:,} raw, {n:,} unique complaint IDs")


def product_values(con, tables: Path) -> None:
    df = con.execute(
        """
        SELECT Product, coalesce("Sub-product", '(none)') AS sub_product,
               count(*) AS n,
               sum(CASE WHEN length(trim("Consumer complaint narrative")) >= 50 THEN 1 ELSE 0 END) AS n_with_narrative,
               min("Date received") AS first_received, max("Date received") AS last_received
        FROM allc WHERE lower(Product) LIKE '%card%'
        GROUP BY 1, 2 ORDER BY 1, 3 DESC
        """
    ).df()
    df.to_csv(tables / "product_values.csv", index=False)
    print("[prep] Product / Sub-product values containing 'card' (before filtering):")
    print(df.to_string(index=False))


def main() -> None:
    cfg = load_config()
    seed = seed_everything()
    dcfg, scfg = cfg["data"], cfg["splits"]
    tables = path("tables_dir")
    tables.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    read_archive(con)
    product_values(con, tables)

    df = con.execute(
        """
        SELECT CAST("Complaint ID" AS BIGINT)          AS complaint_id,
               CAST("Date received" AS DATE)           AS date_received,
               Product                                 AS product,
               "Sub-product"                           AS sub_product,
               Issue                                   AS issue,
               "Sub-issue"                             AS sub_issue,
               Company                                 AS company,
               "Consumer complaint narrative"          AS narrative
        FROM allc
        WHERE Product IN (SELECT unnest($products))
          AND "Sub-product" IN (SELECT unnest($subs))
          AND CAST("Date received" AS DATE) >= CAST($start AS DATE)
          AND length(trim("Consumer complaint narrative")) >= $min_chars
        ORDER BY date_received, complaint_id
        """,
        {
            "products": dcfg["products"],
            "subs": dcfg["credit_card_sub_products"],
            "start": dcfg["start_date"],
            "min_chars": dcfg["min_narrative_chars"],
        },
    ).df()
    df["date_received"] = pd.to_datetime(df["date_received"])
    # Harmonise renamed issues (taxonomy drift, see config.data.issue_aliases).
    aliases = dcfg.get("issue_aliases") or {}
    df["issue_original"] = df["issue"]
    df["issue"] = df["issue"].replace(aliases)
    for old, new in aliases.items():
        print(f"[prep] alias: {(df.issue_original == old).sum():,} rows '{old}' -> '{new}'")
    print(f"\n[prep] filtered credit-card complaints with narrative: {len(df):,} "
          f"({df.date_received.min().date()} .. {df.date_received.max().date()})")

    # Issue taxonomy drift check: issue counts per year.
    by_year = pd.crosstab(df["issue"], df["date_received"].dt.year)
    by_year = by_year.loc[by_year.sum(axis=1).sort_values(ascending=False).index]
    by_year.to_csv(tables / "issues_by_year.csv")
    print("\n[prep] issues by year:")
    print(by_year.to_string())

    # Labels: top-N issues in the training period, rest -> Other.
    tr = scfg["train"]
    in_train = df["date_received"].between(tr["start"], tr["end"])
    top = df.loc[in_train, "issue"].value_counts().head(dcfg["n_top_issues"]).index.tolist()
    other = dcfg["other_label"]
    df["label"] = np.where(df["issue"].isin(top), df["issue"], other)
    labels = top + [other]

    counts = df.loc[in_train, "label"].value_counts()
    lab = pd.DataFrame({
        "label_id": range(len(labels)),
        "label": labels,
        "train_period_count": [int(counts.get(l, 0)) for l in labels],
    })
    lab["train_period_share"] = (lab["train_period_count"] / lab["train_period_count"].sum()).round(4)
    lab["all_filtered_count"] = [int((df["label"] == l).sum()) for l in labels]
    lab.to_csv(tables / "labels.csv", index=False)
    print("\n[prep] labels:")
    print(lab.to_string(index=False))
    merged = sorted(set(df.loc[df.label == other, "issue"]))
    pd.Series(merged, name="issue_merged_into_other").to_csv(tables / "other_issues.csv", index=False)

    # Splits.
    rng = np.random.default_rng(seed)
    splits_dir = path("splits_dir")
    splits_dir.mkdir(parents=True, exist_ok=True)

    def window(name):
        s = scfg[name]
        return df[df["date_received"].between(s["start"], s["end"])]

    # Train: stratified sample = class proportions of the period kept exactly.
    pool = window("train")
    n = scfg["train"]["size"]
    frac = n / len(pool)
    parts = []
    for lbl, g in pool.groupby("label"):
        k = int(round(len(g) * frac))
        parts.append(g.sample(n=min(k, len(g)), random_state=seed))
    train = pd.concat(parts)
    # rounding fix to hit exactly n
    if len(train) > n:
        train = train.sample(n=n, random_state=seed)
    elif len(train) < n:
        extra = pool.drop(train.index).sample(n=n - len(train), random_state=seed)
        train = pd.concat([train, extra])

    val = window("validation").sample(n=scfg["validation"]["size"], random_state=seed)
    test = window("test").sample(n=scfg["test"]["size"], random_state=seed)
    test_subset = test.sample(n=scfg["test_subset_size"], random_state=seed)
    prompt_dev = val.sample(n=scfg["prompt_dev_size"], random_state=seed)

    out = {"train": train, "validation": val, "test": test,
           "test_subset": test_subset, "prompt_dev": prompt_dev}
    for name, part in out.items():
        part.sort_values("complaint_id")[["complaint_id"]].to_csv(
            splits_dir / f"{name}_ids.csv", index=False)

    # Compact, committed copy of the split texts (train/validation/test, a few MB):
    # lets Colab, Docker and tests run from a fresh clone without the 1.4 GB archive.
    cols = ["complaint_id", "date_received", "issue", "sub_issue", "label", "narrative"]
    ids = pd.concat([train, val, test])["complaint_id"].unique()
    (df[df.complaint_id.isin(ids)][cols].sort_values("complaint_id")
       .to_parquet(splits_dir / "split_texts.parquet", index=False, compression="zstd"))

    # Monitoring = every filtered complaint (no file needed, it is the parquet itself).
    path("processed").parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path("processed"), index=False)

    sizes = pd.DataFrame({
        name: part["label"].value_counts().reindex(labels, fill_value=0)
        for name, part in out.items()
    })
    sizes.loc["TOTAL"] = sizes.sum()
    sizes["pool_train"] = pool["label"].value_counts().reindex(labels, fill_value=0).tolist() + [len(pool)]
    sizes.to_csv(tables / "split_sizes.csv")
    print("\n[prep] split sizes by label:")
    print(sizes.to_string())
    print(f"\n[prep] pools: train {len(pool):,}, validation {len(window('validation')):,}, "
          f"test {len(window('test')):,}; monitoring (all filtered) {len(df):,}")


if __name__ == "__main__":
    main()
