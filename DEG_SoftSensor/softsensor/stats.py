"""Lightweight statistics for small-sample model comparison (pure numpy).

Avoids scipy.stats (broken BLAS path). Implements bootstrap CIs and the
Wilcoxon signed-rank test from scratch.
"""

from __future__ import annotations

import numpy as np


def bootstrap_ci(values, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for the mean of `values`."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return float(v.mean()), lo, hi


def wilcoxon_signed_rank(a, b):
    """Two-sided Wilcoxon signed-rank test on paired samples a, b.

    Returns (statistic_W, p_value). Uses a normal approximation with tie and
    continuity correction (adequate for n >= ~10 pairs, typical for CV folds).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0, 1.0
    ranks = _rankdata(np.abs(d))
    W_plus = float(np.sum(ranks[d > 0]))
    W_minus = float(np.sum(ranks[d < 0]))
    W = min(W_plus, W_minus)
    mean_W = n * (n + 1) / 4.0
    # tie correction
    _, counts = np.unique(np.abs(d), return_counts=True)
    tie = np.sum(counts**3 - counts)
    var_W = n * (n + 1) * (2 * n + 1) / 24.0 - tie / 48.0
    if var_W <= 0:
        return W, 1.0
    z = (W - mean_W + 0.5 * np.sign(mean_W - W)) / np.sqrt(var_W)
    p = 2.0 * (1.0 - _norm_cdf(abs(z)))
    return W, float(min(1.0, p))


def _rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # average rank, 1-based
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def _norm_cdf(z):
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(z / sqrt(2)))
