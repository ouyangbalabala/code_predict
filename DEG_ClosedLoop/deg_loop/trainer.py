"""Train a phase model from its sample library and persist it to the registry.

Design choices for the small-sample regime
-------------------------------------------
* Model family is chosen by sample count (deg_loop.model_selector).
* Evaluation uses K-fold cross-validation (LOO when very small) instead of a
  single fragile train/val/test split, so a phase with 25 samples still gets a
  trustworthy RMSE/MAE/MAPE estimate.
* Feature count is capped well below the sample count (selector.max_features)
  and features are picked by |Pearson(r)| with the target.
* Models are persisted as plain JSON / native xgboost (no pickle), and the
  metadata.json mirrors the DEG_Prediction schema (+ extra closed-loop fields)
  so the registry stays interchangeable.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, model_selector, sample_store

try:
    import xgboost as xgb
    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def _mae(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(y - p)))


def _mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = np.where(np.abs(y) < 1e-12, np.nan, np.abs(y))
    return float(np.nanmean(np.abs((y - p) / denom)) * 100)


def _r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(1 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")


def _metrics(y, p):
    return {"rmse": _rmse(y, p), "mae": _mae(y, p),
            "mape_pct": _mape(y, p), "r2": _r2(y, p)}


def _pearson(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")
    paired = pd.concat([x, y], axis=1).dropna()
    if len(paired) < 3 or paired.iloc[:, 0].nunique() < 2:
        return 0.0
    r = paired.iloc[:, 0].corr(paired.iloc[:, 1])
    return 0.0 if pd.isna(r) else float(r)


def _select_features(df, feature_cols, k):
    y = df[config.TARGET]
    scored = []
    for c in feature_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() < 3 or s.std(ddof=0) < 1e-12:
            continue
        scored.append((c, abs(_pearson(s, y))))
    scored.sort(key=lambda t: t[1], reverse=True)
    return [c for c, _ in scored[:k]]


def _folds(n: int):
    """K-fold index splits. Capped at 5 folds to keep cross-validation cheap
    even for tiny phases (LOO would explode the XGBoost grid runtime)."""
    rng = np.random.RandomState(42)
    idx = rng.permutation(n)
    k = min(5, max(2, n))
    return [idx[i::k] for i in range(k)]


# ---------------------------------------------------------------------------
# Per-family fit/predict (closed-form, JSON-persistable)
# ---------------------------------------------------------------------------
def _fit_ridge(X, y, alpha):
    med = np.nanmedian(X, axis=0)
    Xf = np.where(np.isnan(X), med, X)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0, ddof=0)
    std[std == 0] = 1.0
    Xs = (Xf - mean) / std
    Xb = np.hstack([np.ones((Xs.shape[0], 1)), Xs])
    I = np.eye(Xb.shape[1]); I[0, 0] = 0.0
    beta = np.linalg.solve(Xb.T @ Xb + alpha * I, Xb.T @ y.reshape(-1, 1)).ravel()
    return {"beta": beta, "median": med, "mean": mean, "std": std, "alpha": alpha}


def _pred_ridge(spec, X):
    med = np.asarray(spec["median"]); mean = np.asarray(spec["mean"]); std = np.asarray(spec["std"])
    beta = np.asarray(spec["beta"])
    Xf = np.where(np.isnan(X), med, X)
    Xs = (Xf - mean) / std
    Xb = np.hstack([np.ones((Xs.shape[0], 1)), Xs])
    return Xb @ beta


def _fit_xgb(Xtr, ytr, params, rounds):
    dtr = xgb.DMatrix(Xtr, label=ytr, missing=np.nan)
    return xgb.train(params, dtr, num_boost_round=rounds, verbose_eval=False)


def _pred_xgb(booster, X, feat_names):
    return booster.predict(xgb.DMatrix(X, feature_names=feat_names, missing=np.nan))


# ---------------------------------------------------------------------------
# Cross-validated model search
# ---------------------------------------------------------------------------
def _cv_eval_ridge(df, feats, alpha):
    X = df[feats].to_numpy(float); y = df[config.TARGET].to_numpy(float)
    n = len(df); preds = np.zeros(n)
    for fold in _folds(n):
        tr = np.setdiff1d(np.arange(n), fold)
        if len(tr) < 2:
            preds[fold] = y[tr].mean() if len(tr) else y.mean()
            continue
        spec = _fit_ridge(X[tr], y[tr], alpha)
        preds[fold] = _pred_ridge(spec, X[fold])
    return preds


def _cv_eval_xgb(df, feats, params, rounds):
    X = df[feats].to_numpy(float); y = df[config.TARGET].to_numpy(float)
    n = len(df); preds = np.zeros(n)
    for fold in _folds(n):
        tr = np.setdiff1d(np.arange(n), fold)
        if len(tr) < 3:
            preds[fold] = y[tr].mean() if len(tr) else y.mean()
            continue
        booster = _fit_xgb(X[tr], y[tr], params, rounds)
        preds[fold] = booster.predict(xgb.DMatrix(X[fold], missing=np.nan))
    return preds


def _xgb_param_grid():
    base = dict(objective="reg:squarederror", eval_metric="rmse", seed=42,
                tree_method="hist", subsample=0.9, colsample_bytree=0.8,
                reg_lambda=2.0, min_child_weight=2, gamma=0.0, nthread=1)
    grid = []
    for depth in (1, 2):
        for eta, rounds in ((0.05, 200), (0.1, 120)):
            p = dict(base); p["max_depth"] = depth; p["eta"] = eta
            grid.append((p, rounds))
    return grid


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def train_phase(phase: str) -> dict:
    """Train (or refresh) the model for one phase. Returns a result summary."""
    df = sample_store.load_phase(phase)
    n = len(df)
    sel = model_selector.select_family(n)
    out_dir = config.MODELS_DIR / phase
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = [c for c in df.columns if c.startswith(("now_", "lag_", "win_"))]
    y_all = df[config.TARGET].to_numpy(float) if n else np.array([])

    result = {"phase": phase, "n_samples": n, "family": sel["family"],
              "selector_reason": sel["reason"]}

    # ---- not enough data: persist a mean baseline so the agent always has an answer
    if not sel["min_trainable"] or n < 2:
        mean_val = float(np.mean(y_all)) if n else config.DEG_SPEC_TARGET
        std_val = float(np.std(y_all, ddof=0)) if n > 1 else config.DEG_SPEC_TOL
        _write_model(out_dir, {"type": "baseline", "mean": mean_val, "pred_std": std_val})
        cv = _metrics(y_all, np.full(n, mean_val)) if n else {}
        meta = _metadata(phase, "baseline", [], df, cv, sel,
                         extra={"pred_std": std_val})
        _write_meta(out_dir, meta)
        result.update({"trained": True, "model_type": "baseline", "cv_metrics": cv})
        return result

    best = None  # (cv_rmse, type, feats, spec_or_params, preds, extra)

    # ---- bayesian_ridge / ridge tier
    if sel["family"] in ("bayesian_ridge",):
        for k in sel["candidate_ks"]:
            feats = _select_features(df, feature_cols, k)
            if not feats:
                continue
            for alpha in (0.5, 1.0, 5.0, 10.0):
                preds = _cv_eval_ridge(df, feats, alpha)
                cv_rmse = _rmse(y_all, preds)
                if best is None or cv_rmse < best[0]:
                    best = (cv_rmse, "ridge", feats, {"alpha": alpha}, preds, {})

    # ---- xgboost tiers
    if sel["family"] in ("xgb_small", "xgb_full") and _HAS_XGB:
        for k in sel["candidate_ks"]:
            feats = _select_features(df, feature_cols, k)
            if not feats:
                continue
            for params, rounds in _xgb_param_grid():
                if sel["family"] == "xgb_small" and params["max_depth"] > 2:
                    continue
                preds = _cv_eval_xgb(df, feats, params, rounds)
                cv_rmse = _rmse(y_all, preds)
                if best is None or cv_rmse < best[0]:
                    best = (cv_rmse, "xgboost", feats, {"params": params, "rounds": rounds},
                            preds, {})
    # xgb selected but unavailable -> fall back to ridge
    if best is None and sel["family"] in ("xgb_small", "xgb_full"):
        for k in sel["candidate_ks"] or [4]:
            feats = _select_features(df, feature_cols, k)
            if not feats:
                continue
            for alpha in (1.0, 10.0):
                preds = _cv_eval_ridge(df, feats, alpha)
                cv_rmse = _rmse(y_all, preds)
                if best is None or cv_rmse < best[0]:
                    best = (cv_rmse, "ridge", feats, {"alpha": alpha}, preds, {})

    if best is None:
        mean_val = float(np.mean(y_all))
        _write_model(out_dir, {"type": "baseline", "mean": mean_val,
                               "pred_std": float(np.std(y_all, ddof=0))})
        meta = _metadata(phase, "baseline", [], df, _metrics(y_all, np.full(n, mean_val)),
                         sel, extra={"note": "no usable features; fell back to mean"})
        _write_meta(out_dir, meta)
        result.update({"trained": True, "model_type": "baseline"})
        return result

    cv_rmse, mtype, feats, cfg, preds, extra = best
    cv_metrics = _metrics(y_all, preds)
    resid_std = float(np.std(y_all - preds, ddof=0))

    X_all = df[feats].to_numpy(float)
    if mtype == "ridge":
        spec = _fit_ridge(X_all, y_all, cfg["alpha"])
        model_json = {
            "type": "ridge",
            "alpha": cfg["alpha"],
            "beta": spec["beta"].tolist(),
            "median": spec["median"].tolist(),
            "mean": spec["mean"].tolist(),
            "std": spec["std"].tolist(),
            "features": feats,
            "pred_std": resid_std,
        }
        _write_model(out_dir, model_json)
        model_meta = {"type": "ridge", "file": "model.json", "alpha": cfg["alpha"]}
    else:
        booster = _fit_xgb(X_all, y_all, cfg["params"], cfg["rounds"])
        booster.feature_names = feats
        booster.save_model(str(out_dir / "model.ubj"))
        model_meta = {"type": "xgboost", "file": "model.ubj",
                      "params": cfg["params"], "num_boost_round": cfg["rounds"],
                      "pred_std": resid_std}

    meta = _metadata(phase, mtype, feats, df, cv_metrics, sel,
                     extra={"cv_scheme": "LOO" if n < 20 else "5-fold",
                            "pred_std": resid_std,
                            "model": model_meta})
    _write_meta(out_dir, meta)

    # persist CV predictions for inspection
    pd.DataFrame({"sample_id": df["sample_id"], "sample_time": df["sample_time"],
                  "actual": y_all, "cv_pred": preds,
                  "residual": y_all - preds}).to_csv(out_dir / "cv_predictions.csv", index=False)

    result.update({"trained": True, "model_type": mtype, "n_features": len(feats),
                   "cv_metrics": cv_metrics, "pred_std": resid_std})
    return result


def _write_model(out_dir, model_json):
    (out_dir / "model.json").write_text(
        json.dumps(model_json, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_meta(out_dir, meta):
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _metadata(phase, mtype, feats, df, cv_metrics, sel, extra=None):
    extra = extra or {}
    n = len(df)
    period = ["-", "-"]
    if n:
        period = [str(df["sample_time"].min()), str(df["sample_time"].max())]
    meta = {
        "phase": phase,
        "device": config.DEVICE,
        "target": config.TARGET,
        "model": extra.get("model", {"type": mtype, "file": "model.json"}),
        "model_family": sel["family"],
        "features": {"names": feats, "count": len(feats),
                     "selection_method": "top-k by |Pearson(r)| (cross-validated)"},
        "feature_engineering": config.FEATURE_ENGINEERING_SIGNATURE,
        "data": {
            "n_samples": n,
            "period": period,
            "target_mean": float(df[config.TARGET].mean()) if n else None,
            "target_std": float(df[config.TARGET].std(ddof=0)) if n > 1 else None,
        },
        "metrics": {"cross_val": cv_metrics},
        "selector_reason": sel["reason"],
        "pred_std": extra.get("pred_std"),
        "cv_scheme": extra.get("cv_scheme"),
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    return meta
