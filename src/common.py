"""Shared helpers: config loading, seeding, split loading, results logging."""
from __future__ import annotations

import json
import os
import random
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    """Absolute path for a key under `paths:` in config.yaml."""
    return ROOT / load_config()["paths"][key]


def seed_everything(seed: int | None = None) -> int:
    seed = load_config()["random_seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    return seed


def load_labels() -> list[str]:
    """Ordered label list (top-N issues + Other), created by prep.py."""
    df = pd.read_csv(path("tables_dir") / "labels.csv")
    return df["label"].tolist()


def load_split(name: str) -> pd.DataFrame:
    """Return complaints of a split (train/validation/test/test_subset/prompt_dev)."""
    ids = pd.read_csv(path("splits_dir") / f"{name}_ids.csv")["complaint_id"]
    compact = path("splits_dir") / "split_texts.parquet"
    data = pd.read_parquet(compact if compact.exists() else path("processed"))
    out = data.set_index("complaint_id").loc[ids].reset_index()
    return out


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "uncommitted"


def log_result(stage: str, model: str, split: str, metrics: dict, **extra) -> None:
    """Append one result to report/results_history.jsonl (Constitution §17)."""
    rec = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "stage": stage,
        "model": model,
        "split": split,
        **metrics,
        **extra,
    }
    p = path("results_history")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
