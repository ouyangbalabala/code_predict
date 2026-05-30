"""Unified evaluation harness for wide-feature baselines.

Runs repeated stratified CV, collects per-fold metrics (for mean +/- CI) and
out-of-fold averaged predictions (for overall + per-regime + uncertainty),
returning a structured result dict per model.
"""

from __future__ import annotations

import numpy as np

from . import metrics as M
from . import splits as S
from . import stats as ST


def prepare_wide(ds):
    """Return (X, y, regime, sample_time) for labeled samples with full sequences.

    Restricting to full-sequence samples keeps the wide-feature and the
    (future) sequence models evaluated on the *same* set for fair comparison.
    """
    wide = ds.wide.reset_index(drop=True)
    full = wide["sequence_full"].astype(bool).to_numpy()
    X = wide[ds.feature_names].astype(float).to_numpy()[full]
    y = wide.loc[full, "target_DEG_pct"].astype(float).to_numpy()
    regime = wide.loc[full, "regime"].astype(object).to_numpy()
    st = wide.loc[full, "sample_time"].to_numpy()
    return X, y, regime, st


def evaluate_model(
    factory,
    X,
    y,
    regime,
    *,
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 0,
    per_regime_model: bool = False,
) -> dict:
    """Evaluate one model factory via repeated stratified CV.

    per_regime_model: if True, factory() is a PerRegimeWrapper-like object whose
        fit/predict take an extra `regime` argument (ablation D baseline).
    """
    oof: dict[int, list] = {}
    oof_std: dict[int, list] = {}
    fold_rmse: list[float] = []

    for rep, k, tr, te in S.repeated_stratified_cv(regime, n_splits, n_repeats, seed):
        if per_regime_model:
            mdl = factory().fit(X[tr], y[tr], regime[tr])
            pred = mdl.predict(X[te], regime[te])
            std = None
        else:
            mdl = factory().fit(X[tr], y[tr])
            pred = mdl.predict(X[te])
            std = mdl.predict_std(X[te]) if hasattr(mdl, "predict_std") else None
        fold_rmse.append(M.rmse(y[te], pred))
        for i, idx in enumerate(te):
            oof.setdefault(int(idx), []).append(float(pred[i]))
            if std is not None:
                oof_std.setdefault(int(idx), []).append(float(std[i]))

    idx = sorted(oof)
    y_true = y[idx]
    y_pred = np.array([np.mean(oof[i]) for i in idx])
    reg = regime[idx]

    result = {
        "overall": M.point_metrics(y_true, y_pred),
        "per_regime": M.per_regime_metrics(y_true, y_pred, reg),
        "fold_rmse": fold_rmse,
        "fold_rmse_mean_ci": ST.bootstrap_ci(fold_rmse),
        "_oof_idx": idx,
        "_oof_pred": y_pred.tolist(),
    }
    if oof_std:
        mu = y_pred
        sigma = np.array([np.mean(oof_std[i]) for i in idx])
        result["interval"] = M.interval_metrics(y_true, mu, sigma)
    return result


def run_suite(ds, baselines: dict, **kw) -> dict:
    """Evaluate a dict of {name: factory}; returns {name: result}."""
    X, y, regime, _ = prepare_wide(ds)
    results = {}
    for name, factory in baselines.items():
        results[name] = evaluate_model(factory, X, y, regime, **kw)
    return results


def results_table(results: dict) -> str:
    """Format a comparison table (sorted by overall RMSE)."""
    rows = []
    for name, r in results.items():
        o = r["overall"]
        mean, lo, hi = r["fold_rmse_mean_ci"]
        rows.append((name, o["rmse"], lo, hi, o["mae"], o["r2"], o["rpd"],
                     o["mape_pct"], r["per_regime"]["macro_rmse"]))
    rows.sort(key=lambda x: x[1])
    head = (f"{'model':14s} {'RMSE':>7s} {'[95% CI fold]':>17s} {'MAE':>7s} "
            f"{'R2':>7s} {'RPD':>6s} {'MAPE%':>6s} {'macroRMSE':>9s}")
    lines = [head, "-" * len(head)]
    for n, rmse, lo, hi, mae, r2, rpd, mape, mac in rows:
        lines.append(f"{n:14s} {rmse:7.4f} [{lo:6.4f},{hi:6.4f}] {mae:7.4f} "
                     f"{r2:7.3f} {rpd:6.3f} {mape:6.3f} {mac:9.4f}")
    return "\n".join(lines)
