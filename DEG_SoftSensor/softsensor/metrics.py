"""Evaluation metrics for small-sample, low-variance soft sensing.

Grouped per RESEARCH_PLAN.md section 5:
  5.1 point accuracy : rmse, mae, r2, mape, rpd, nrmse
  5.3 uncertainty    : picp, mpiw, nll_gaussian, crps_gaussian
Statistical helpers (Wilcoxon, bootstrap CI) live in stats.py callers.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# 5.1 Point-prediction accuracy
# ---------------------------------------------------------------------------
def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = np.abs(y_true) > 1e-9
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def rpd(y_true, y_pred) -> float:
    """Residual Prediction Deviation = std(y) / RMSE. Standard in soft sensing.

    >2 usable, >2.5 good, >3 excellent. More robust than R^2 for low-variance y.
    """
    r = rmse(y_true, y_pred)
    s = float(np.std(np.asarray(y_true, float), ddof=1))
    return float(s / r) if r > 0 else float("inf")


def nrmse(y_true, y_pred) -> float:
    """RMSE normalized by the target range (max-min)."""
    y_true = np.asarray(y_true, float)
    rng = float(y_true.max() - y_true.min())
    return float(rmse(y_true, y_pred) / rng) if rng > 0 else float("nan")


def point_metrics(y_true, y_pred) -> dict:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "mape_pct": mape(y_true, y_pred),
        "rpd": rpd(y_true, y_pred),
        "nrmse": nrmse(y_true, y_pred),
        "n": int(len(y_true)),
    }


# ---------------------------------------------------------------------------
# 5.3 Uncertainty / prediction-interval quality
# ---------------------------------------------------------------------------
def picp(y_true, lower, upper) -> float:
    """Prediction Interval Coverage Probability (fraction inside [lower, upper])."""
    y_true = np.asarray(y_true, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mpiw(lower, upper) -> float:
    """Mean Prediction Interval Width."""
    return float(np.mean(np.asarray(upper, float) - np.asarray(lower, float)))


def nll_gaussian(y_true, mu, sigma) -> float:
    """Mean Gaussian negative log-likelihood."""
    y_true, mu, sigma = (np.asarray(a, float) for a in (y_true, mu, sigma))
    sigma = np.clip(sigma, 1e-6, None)
    return float(np.mean(0.5 * np.log(2 * np.pi * sigma**2) + (y_true - mu) ** 2 / (2 * sigma**2)))


def crps_gaussian(y_true, mu, sigma) -> float:
    """Closed-form CRPS for a Gaussian predictive distribution (lower is better)."""
    from math import sqrt, pi
    y_true, mu, sigma = (np.asarray(a, float) for a in (y_true, mu, sigma))
    sigma = np.clip(sigma, 1e-6, None)
    z = (y_true - mu) / sigma
    # standard normal pdf/cdf without scipy
    pdf = np.exp(-0.5 * z**2) / sqrt(2 * pi)
    cdf = 0.5 * (1.0 + _erf(z / sqrt(2)))
    return float(np.mean(sigma * (z * (2 * cdf - 1) + 2 * pdf - 1.0 / sqrt(pi))))


def _erf(x):
    """Vectorized erf via numpy (Abramowitz-Stegun 7.1.26)."""
    x = np.asarray(x, float)
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return sign * y


def interval_metrics(y_true, mu, sigma, z: float = 1.96) -> dict:
    """All uncertainty metrics for a Gaussian predictive distribution."""
    lower, upper = mu - z * sigma, mu + z * sigma
    return {
        "picp": picp(y_true, lower, upper),
        "mpiw": mpiw(lower, upper),
        "nll": nll_gaussian(y_true, mu, sigma),
        "crps": crps_gaussian(y_true, mu, sigma),
        "nominal_coverage": float(2 * (0.5 * (1 + _erf(z / np.sqrt(2)))) - 1),
    }


# ---------------------------------------------------------------------------
# Per-regime aggregation
# ---------------------------------------------------------------------------
def per_regime_metrics(y_true, y_pred, regime) -> dict:
    """Point metrics broken down by operating regime + macro average."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    regime = np.asarray(regime, dtype=object)
    out: dict = {"overall": point_metrics(y_true, y_pred), "by_regime": {}}
    rmses = []
    for reg in sorted(set(regime.tolist())):
        m = regime == reg
        if m.sum() >= 2:
            pm = point_metrics(y_true[m], y_pred[m])
            out["by_regime"][reg] = pm
            rmses.append(pm["rmse"])
    out["macro_rmse"] = float(np.mean(rmses)) if rmses else float("nan")
    return out
