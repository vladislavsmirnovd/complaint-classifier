"""Metric code shared by every model (Constitution §6: same metric code for all).

Predictions that are not a valid label (e.g. an unparseable LLM answer stored as
"__INVALID__") are simply wrong: they count as a miss for the true class and as a
prediction of no real class, so they lower recall without being dropped.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

INVALID = "__INVALID__"


def macro_f1(y_true, y_pred, labels) -> float:
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def per_class_f1(y_true, y_pred, labels) -> dict[str, float]:
    scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {l: float(s) for l, s in zip(labels, scores)}


def summary(y_true, y_pred, labels) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "n": int(len(y_true)),
        "macro_f1": macro_f1(y_true, y_pred, labels),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "invalid_rate": float(np.mean(y_pred == INVALID)),
    }


def bootstrap_ci(y_true, y_pred, labels, n_resamples=1000, ci=0.95, seed=42) -> tuple[float, float]:
    """Percentile bootstrap CI of macro-F1: resample items with replacement."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = np.empty(n_resamples)
    for b in range(n_resamples):
        idx = rng.integers(0, n, n)
        stats[b] = macro_f1(y_true[idx], y_pred[idx], labels)
    lo, hi = np.quantile(stats, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(lo), float(hi)


def paired_bootstrap(y_true, pred_a, pred_b, labels, n_resamples=1000, ci=0.95, seed=42) -> dict:
    """Bootstrap of macro-F1(a) - macro-F1(b) using the SAME resampled items for both.

    Pairing removes the noise that comes from which items happen to be drawn, so the
    interval of the difference is much tighter than comparing two separate CIs.
    p_value: share of resamples where the difference has the opposite sign (one-sided).
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_resamples)
    for b in range(n_resamples):
        idx = rng.integers(0, n, n)
        diffs[b] = macro_f1(y_true[idx], pred_a[idx], labels) - macro_f1(y_true[idx], pred_b[idx], labels)
    observed = macro_f1(y_true, pred_a, labels) - macro_f1(y_true, pred_b, labels)
    lo, hi = np.quantile(diffs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    p = float(np.mean(diffs <= 0)) if observed > 0 else float(np.mean(diffs >= 0))
    return {"diff": float(observed), "ci_low": float(lo), "ci_high": float(hi), "p_value": p}


def confusion(y_true, y_pred, labels):
    """Confusion matrix with an extra column for invalid predictions."""
    cols = list(labels) + [INVALID]
    return confusion_matrix(y_true, y_pred, labels=cols)[: len(labels)], cols
