"""Load a trained phase model and predict DEG (with an uncertainty band)."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from . import config

try:
    import xgboost as xgb
    _HAS_XGB = True
except Exception:  # pragma: no cover
    _HAS_XGB = False


def has_model(phase: str) -> bool:
    return (config.MODELS_DIR / phase / "metadata.json").exists()


def load_meta(phase: str) -> dict:
    return json.loads((config.MODELS_DIR / phase / "metadata.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=16)
def _load(phase: str, mtime: float):
    """Cached load keyed on metadata mtime so retrains invalidate the cache."""
    meta = load_meta(phase)
    mdir = config.MODELS_DIR / phase
    mtype = meta["model"]["type"]
    if mtype == "baseline":
        spec = json.loads((mdir / "model.json").read_text(encoding="utf-8"))
        return ("baseline", spec, meta)
    if mtype == "ridge":
        spec = json.loads((mdir / "model.json").read_text(encoding="utf-8"))
        return ("ridge", spec, meta)
    if mtype == "xgboost":
        if not _HAS_XGB:
            raise RuntimeError("xgboost not installed but phase model needs it")
        booster = xgb.Booster()
        booster.load_model(str(mdir / meta["model"]["file"]))
        return ("xgboost", booster, meta)
    raise ValueError(f"unknown model type {mtype}")


def _loader(phase: str):
    mt = (config.MODELS_DIR / phase / "metadata.json").stat().st_mtime
    return _load(phase, mt)


def predict(phase: str, feature_row: dict) -> dict:
    """Predict DEG for a feature row using the phase model.

    Returns {phase, prediction, pred_std, lower, upper, model_type, n_features}.
    """
    kind, model, meta = _loader(phase)
    pred_std = meta.get("pred_std") or config.DEG_SPEC_TOL

    if kind == "baseline":
        pred = float(model["mean"])
    else:
        feats = meta["features"]["names"]
        x = np.array([[_f(feature_row.get(c)) for c in feats]], dtype=float)
        if kind == "ridge":
            med = np.asarray(model["median"]); mean = np.asarray(model["mean"])
            std = np.asarray(model["std"]); beta = np.asarray(model["beta"])
            xf = np.where(np.isnan(x), med, x)
            xs = (xf - mean) / std
            xb = np.hstack([np.ones((1, 1)), xs])
            pred = float((xb @ beta)[0])
        else:  # xgboost
            dm = xgb.DMatrix(x, feature_names=feats, missing=np.nan)
            pred = float(model.predict(dm)[0])

    return {
        "phase": phase,
        "prediction": pred,
        "pred_std": float(pred_std),
        "lower": pred - 2 * float(pred_std),
        "upper": pred + 2 * float(pred_std),
        "model_type": kind,
        "model_family": meta.get("model_family"),
        "n_features": meta.get("features", {}).get("count", 0),
        "cv_rmse": meta.get("metrics", {}).get("cross_val", {}).get("rmse"),
    }


def _f(v):
    if v is None:
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")
