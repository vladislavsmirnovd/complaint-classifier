"""Pick ONE fixed few-shot example per label from the training split.

Rule: the most *typical* complaint of each class = highest cosine similarity to the
class centroid in TF-IDF space, among narratives of 300-900 characters (short
enough for the prompt). Random picks were tried first and gave mislabeled-looking
examples (label noise), which would teach the LLM the wrong thing.
Output: prompts/few_shot_examples.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, load_labels, load_split, path  # noqa: E402


def main() -> None:
    b = load_config()["baseline"]
    tr = load_split("train")
    vec = TfidfVectorizer(ngram_range=tuple(b["ngram_range"]), min_df=b["min_df"], sublinear_tf=True)
    X = vec.fit_transform(tr.narrative)
    ok = tr.narrative.str.len().between(300, 900).values
    rows = []
    for l in load_labels():
        m = (tr.label == l).values
        centroid = np.asarray(X[m].mean(axis=0))
        centroid /= np.linalg.norm(centroid)
        sim = np.asarray(X @ centroid.T).ravel()     # rows are L2-normalised -> cosine
        sim[~(m & ok)] = -1
        i = int(sim.argmax())
        rows.append({**tr.iloc[i][["complaint_id", "label", "issue", "sub_issue", "narrative"]].to_dict(),
                     "centroid_similarity": round(float(sim[i]), 4)})
    ex = pd.DataFrame(rows)
    ex.to_csv(path("prompts_dir") / "few_shot_examples.csv", index=False)
    for r in ex.itertuples():
        print(f"\n[{r.label}] ({r.sub_issue}) sim={r.centroid_similarity}\n{r.narrative[:350]}")


if __name__ == "__main__":
    main()
