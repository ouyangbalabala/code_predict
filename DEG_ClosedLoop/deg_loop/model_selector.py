"""Pick the most appropriate model family for a phase given its sample count.

This encodes the "样本少时如何充分建模" policy: the fewer labelled samples a
phase has, the simpler / more strongly-regularised the model must be, and the
more we lean on models that expose predictive uncertainty.

    n  < 8      ->  baseline      (phase mean; not enough to fit anything)
    8  <= n<30  ->  bayesian_ridge (linear, L2, gives predictive std)
    30 <= n<80  ->  xgb_small     (depth<=2, heavy regularisation, few features)
    n  >= 80    ->  xgb_full      (full small-sample grid; optional GPR ensemble)

The chosen tier also dictates how many top-k features are allowed (keep the
feature count well below the sample count to avoid overfitting).
"""

from __future__ import annotations

from . import config


def select_family(n_samples: int) -> dict:
    t = config.MODEL_TIERS
    if n_samples < t["baseline_max"]:
        return {
            "family": "baseline",
            "reason": f"样本仅 {n_samples} (<{t['baseline_max']}), 不足以拟合模型, 用相位均值兜底",
            "max_features": 0,
            "candidate_ks": [],
            "exposes_uncertainty": True,
            "min_trainable": False,
        }
    if n_samples < t["ridge_max"]:
        return {
            "family": "bayesian_ridge",
            "reason": f"样本 {n_samples} 偏少, 用带 L2 的贝叶斯岭回归(可给预测区间)",
            "max_features": max(2, n_samples // 4),
            "candidate_ks": _ks(n_samples, [3, 4, 6]),
            "exposes_uncertainty": True,
            "min_trainable": True,
        }
    if n_samples < t["xgb_small_max"]:
        return {
            "family": "xgb_small",
            "reason": f"样本 {n_samples} 中等, 用浅层强正则 XGBoost (depth<=2)",
            "max_features": max(4, n_samples // 6),
            "candidate_ks": _ks(n_samples, [4, 6, 8, 12]),
            "exposes_uncertainty": False,
            "min_trainable": True,
        }
    return {
        "family": "xgb_full",
        "reason": f"样本 {n_samples} 充足, 用完整小样本网格 XGBoost",
        "max_features": max(8, n_samples // 8),
        "candidate_ks": _ks(n_samples, [4, 6, 8, 12, 16, 24]),
        "exposes_uncertainty": False,
        "min_trainable": True,
    }


def _ks(n_samples: int, ks: list[int]) -> list[int]:
    # never let k exceed ~ n/3 (rule of thumb to limit overfit)
    cap = max(2, n_samples // 3)
    return [k for k in ks if k <= cap] or [min(ks)]
