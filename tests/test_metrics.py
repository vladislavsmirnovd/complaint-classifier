import numpy as np

from src.metrics import INVALID, bootstrap_ci, macro_f1, paired_bootstrap, summary

L = ["a", "b", "c"]


def test_macro_f1_perfect_and_invalid_counts_as_wrong():
    y = ["a", "b", "c", "a"]
    assert macro_f1(y, y, L) == 1.0
    with_invalid = ["a", "b", "c", INVALID]
    s = summary(y, with_invalid, L)
    assert s["n"] == 4 and s["accuracy"] == 0.75 and s["invalid_rate"] == 0.25
    assert s["macro_f1"] < 1.0


def test_macro_is_unweighted_mean():
    # class "a" perfect (F1=1), class "b" all wrong (F1=0), class "c" absent but predicted never
    y = ["a"] * 8 + ["b"] * 2
    p = ["a"] * 8 + ["a"] * 2
    # a: P=0.8 R=1 F1=0.889 ; b: 0 ; c: 0 (zero_division=0) -> mean over 3 labels
    assert abs(macro_f1(y, p, L) - (2 * 0.8 / 1.8) / 3) < 1e-9


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(0)
    y = rng.choice(L, 500)
    p = np.where(rng.random(500) < 0.7, y, rng.choice(L, 500))
    lo, hi = bootstrap_ci(y, p, L, n_resamples=200)
    assert lo < macro_f1(y, p, L) < hi


def test_paired_bootstrap_identical_models():
    y = ["a", "b", "c"] * 50
    r = paired_bootstrap(y, y, y, L, n_resamples=100)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0
