"""Train one XGBoost DEG model per process phase (e.g. "stable", "reduced_rate").

Each phase is treated as an independent modeling sub-task:
  - Take the slice of Wide_Model_Data belonging to that phase.
  - Inside the phase, slice train / validation / test by sample_time (70 / 15 / 15).
  - Grid-search top-k features and XGBoost hyperparameters using the validation split.
  - Retrain the winning configuration on train + validation, evaluate on test.
  - Persist the model and a self-describing metadata.json so a downstream agent
    can route a new sample to the right phase model purely from those files.

Outputs (one directory per phase):
    outputs/deg_xgboost_analysis/<phase>/
        model.json
        metadata.json
        trials.csv
        feature_importance.csv
        test_predictions.csv

A top-level overall_summary.json aggregates per-phase test metrics.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for dep in [ROOT / ".model_deps", ROOT / ".scipy_pkg", ROOT / ".xgb_pkg"]:
    if dep.exists():
        sys.path.insert(0, str(dep))

import xgboost as xgb


DATASET = ROOT / "outputs" / "deg_nn_dataset" / "DEG_NN_Dataset.xlsx"
OUT = ROOT / "outputs" / "deg_xgboost_analysis"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "target_DEG_pct"

# Feature engineering signature mirrored from build_deg_dataset.py. Persisted into
# every metadata.json so an inference agent knows how to recreate features for a
# new lab sample (sample_time + 8h of process history).
FEATURE_ENGINEERING_SIGNATURE = {
    "version": "v1",
    "freq_minutes": 5,
    "seq_hours": 8,
    "lag_hours": [1, 2, 4, 8],
    "window_hours": [1, 2, 4, 8],
    "window_stats": ["mean", "std", "min", "max"],
    "nearest_tolerance_min": 3,
    "feature_prefixes": ["now_", "lag_<h>h_", "win_<h>h_<var>_<stat>"],
}

# Compact, small-sample-safe hyper-parameter grid.
CANDIDATE_KS = [4, 6, 8, 12]
RIDGE_ALPHAS = [0.1, 1.0, 10.0]
XGB_GRID = [
    {
        "max_depth": d,
        "eta": eta,
        "subsample": subsample,
        "colsample_bytree": colsample,
        "min_child_weight": mcw,
        "gamma": 0.0,
        "lambda": 1.0,
        "alpha": 0.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "seed": 42,
        "tree_method": "hist",
    }
    for d, eta, subsample, colsample, mcw in itertools.product(
        [1, 2],
        [0.03, 0.05, 0.1],
        [0.8, 1.0],
        [0.7, 1.0],
        [1, 3],
    )
]


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def clean_value(value):
    if isinstance(value, (list, tuple)):
        return [clean_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): clean_value(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return [clean_value(v) for v in value.tolist()]
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    return value


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1 - ss_res / ss_tot) if ss_tot != 0 else float("nan")


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_true) < 1e-12, np.nan, np.abs(y_true))
    return float(np.nanmean(np.abs((y_true - y_pred) / denom)) * 100)


def pearson_corr(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")
    paired = pd.concat([x, y], axis=1).dropna()
    if len(paired) < 3 or paired.iloc[:, 0].nunique() < 2 or paired.iloc[:, 1].nunique() < 2:
        return float("nan")
    return float(paired.iloc[:, 0].corr(paired.iloc[:, 1]))


def spearman_corr(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")
    paired = pd.concat([x, y], axis=1).dropna()
    if len(paired) < 3 or paired.iloc[:, 0].nunique() < 2 or paired.iloc[:, 1].nunique() < 2:
        return float("nan")
    return float(
        paired.iloc[:, 0].rank(method="average").corr(paired.iloc[:, 1].rank(method="average"))
    )


def metrics_dict(y_true, y_pred):
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "mape_pct": mape(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_data():
    wide = pd.read_excel(DATASET, sheet_name="Wide_Model_Data")
    cols = pd.read_excel(DATASET, sheet_name="Input_Columns")
    feature_cols = cols.loc[cols["role"] == "feature", "column"].tolist()
    wide["sample_time"] = pd.to_datetime(wide["sample_time"], errors="coerce")
    wide["lab_time"] = pd.to_datetime(wide["lab_time"], errors="coerce")
    wide[TARGET] = pd.to_numeric(wide[TARGET], errors="coerce")
    for c in feature_cols:
        wide[c] = pd.to_numeric(wide[c], errors="coerce")
    return wide, feature_cols


# ---------------------------------------------------------------------------
# Feature diagnostics & selection
# ---------------------------------------------------------------------------


def feature_diagnostics(train_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    y_train = train_df[TARGET]
    rows = []
    for c in feature_cols:
        s = train_df[c]
        rows.append(
            {
                "feature": c,
                "train_missing": int(s.isna().sum()),
                "train_std": float(s.std(ddof=0)) if s.notna().any() else float("nan"),
                "train_mean": float(s.mean()) if s.notna().any() else float("nan"),
                "pearson_r_train": pearson_corr(s, y_train),
                "spearman_r_train": spearman_corr(s, y_train),
            }
        )
    diag = pd.DataFrame(rows)
    diag["abs_pearson"] = diag["pearson_r_train"].abs()
    diag["abs_spearman"] = diag["spearman_r_train"].abs()
    return diag.sort_values(["abs_pearson", "abs_spearman"], ascending=False).reset_index(drop=True)


def select_top_k(diag: pd.DataFrame, k: int) -> list[str]:
    usable = diag.loc[diag["train_std"].fillna(0) > 1e-12]
    return usable.head(k)["feature"].tolist()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def fit_ridge(train_df, y_train, features, alpha):
    X = train_df[features].copy()
    med = X.median()
    mean = X.fillna(med).mean()
    std = X.fillna(med).std(ddof=0).replace(0, 1.0)
    Xs = ((X.fillna(med) - mean) / std).to_numpy(dtype=float)
    Xb = np.hstack([np.ones((Xs.shape[0], 1)), Xs])
    y = np.asarray(y_train, dtype=float).reshape(-1, 1)
    I = np.eye(Xb.shape[1])
    I[0, 0] = 0.0
    beta = np.linalg.solve(Xb.T @ Xb + alpha * I, Xb.T @ y).ravel()
    return {
        "beta": beta,
        "median": med,
        "mean": mean,
        "std": std,
        "features": list(features),
        "alpha": alpha,
    }


def ridge_predict(model, df, features):
    X = df[features].copy().fillna(model["median"])
    X = ((X - model["mean"]) / model["std"]).to_numpy(dtype=float)
    Xb = np.hstack([np.ones((X.shape[0], 1)), X])
    return Xb @ model["beta"]


def fit_xgb(train_df, y_train, val_df, y_val, features, params, num_boost_round=500, early_stopping_rounds=30):
    dtrain = xgb.DMatrix(train_df[features], label=y_train, feature_names=features, missing=np.nan)
    dval = xgb.DMatrix(val_df[features], label=y_val, feature_names=features, missing=np.nan)
    booster = xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=num_boost_round,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=False,
    )
    best_iter = int(getattr(booster, "best_iteration", num_boost_round - 1))
    pred_val = booster.predict(dval, iteration_range=(0, best_iter + 1))
    return booster, best_iter, pred_val


def feature_importance_from_booster(booster, features) -> pd.DataFrame:
    gain = booster.get_score(importance_type="gain")
    rows = [{"feature": f, "importance_gain": float(gain.get(f, 0.0))} for f in features]
    df = pd.DataFrame(rows).sort_values("importance_gain", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


# ---------------------------------------------------------------------------
# Phase-internal split
# ---------------------------------------------------------------------------


def phase_chrono_split(phase_data: pd.DataFrame, ratios=(0.70, 0.15, 0.15)):
    """Slice the phase data chronologically by `sample_time` into train/val/test."""
    data = phase_data.sort_values("sample_time").reset_index(drop=True)
    n = len(data)
    if n < 5:
        raise ValueError(f"Need at least 5 samples to split, got {n}")
    train_end = max(1, int(np.floor(n * ratios[0])))
    val_end = max(train_end + 1, int(np.floor(n * (ratios[0] + ratios[1]))))
    val_end = min(val_end, n - 1)  # ensure non-empty test
    split = np.array(["test"] * n, dtype=object)
    split[:train_end] = "train"
    split[train_end:val_end] = "validation"
    data = data.copy()
    data["_phase_split"] = split
    return data


# ---------------------------------------------------------------------------
# The single-phase modeling sub-task
# ---------------------------------------------------------------------------


def train_phase_model(
    phase_name: str,
    phase_data: pd.DataFrame,
    feature_cols: list[str],
    out_dir: Path,
    *,
    candidate_ks: Iterable[int] = CANDIDATE_KS,
    xgb_grid: list[dict] = None,
    ridge_alphas: Iterable[float] = RIDGE_ALPHAS,
    device: str = "ZCP14",
) -> dict:
    """Train a DEG predictor for ONE process phase and persist everything an
    inference agent needs (model.json + metadata.json + CSVs).
    """
    if xgb_grid is None:
        xgb_grid = XGB_GRID

    out_dir.mkdir(parents=True, exist_ok=True)

    data = phase_chrono_split(phase_data)
    train_df = data[data["_phase_split"] == "train"].copy()
    val_df = data[data["_phase_split"] == "validation"].copy()
    test_df = data[data["_phase_split"] == "test"].copy()
    trainval_df = data[data["_phase_split"].isin(["train", "validation"])].copy()

    y_train = train_df[TARGET].to_numpy(dtype=float)
    y_val = val_df[TARGET].to_numpy(dtype=float)
    y_test = test_df[TARGET].to_numpy(dtype=float)
    y_trainval = trainval_df[TARGET].to_numpy(dtype=float)

    diag = feature_diagnostics(train_df, feature_cols)

    # ------- baselines -------
    train_mean = float(np.mean(y_train))
    pred_val_mean = np.full(len(y_val), train_mean)
    trials = [
        {
            "model": "baseline_mean",
            "k": 0,
            "params": None,
            "val_rmse": rmse(y_val, pred_val_mean),
            "val_mae": mae(y_val, pred_val_mean),
            "val_r2": r2(y_val, pred_val_mean),
            "best_iter": None,
            "selected_features": [],
        }
    ]

    # ------- ridge + xgb grid over candidate ks -------
    ridge_results = []
    xgb_results = []
    for k in candidate_ks:
        selected = select_top_k(diag, k)
        if not selected:
            continue

        for alpha in ridge_alphas:
            model = fit_ridge(train_df, y_train, selected, alpha)
            pred_val = ridge_predict(model, val_df, selected)
            ridge_results.append(
                {
                    "model": "ridge",
                    "k": k,
                    "alpha": alpha,
                    "selected_features": selected,
                    "val_rmse": rmse(y_val, pred_val),
                    "val_mae": mae(y_val, pred_val),
                    "val_r2": r2(y_val, pred_val),
                    "model_obj": model,
                }
            )

        for params in xgb_grid:
            booster, best_iter, pred_val = fit_xgb(
                train_df, y_train, val_df, y_val, selected, params
            )
            xgb_results.append(
                {
                    "model": "xgboost",
                    "k": k,
                    "params": params,
                    "best_iter": best_iter,
                    "selected_features": selected,
                    "val_rmse": rmse(y_val, pred_val),
                    "val_mae": mae(y_val, pred_val),
                    "val_r2": r2(y_val, pred_val),
                    "model_obj": booster,
                }
            )

    # ------- consolidate trials table -------
    for r in ridge_results:
        trials.append(
            {
                "model": "ridge",
                "k": r["k"],
                "alpha": r["alpha"],
                "val_rmse": r["val_rmse"],
                "val_mae": r["val_mae"],
                "val_r2": r["val_r2"],
                "best_iter": None,
                "params": None,
            }
        )
    for r in xgb_results:
        trials.append(
            {
                "model": "xgboost",
                "k": r["k"],
                "alpha": None,
                "max_depth": r["params"]["max_depth"],
                "eta": r["params"]["eta"],
                "subsample": r["params"]["subsample"],
                "colsample_bytree": r["params"]["colsample_bytree"],
                "min_child_weight": r["params"]["min_child_weight"],
                "best_iter": r["best_iter"],
                "val_rmse": r["val_rmse"],
                "val_mae": r["val_mae"],
                "val_r2": r["val_r2"],
            }
        )
    trials_df = pd.DataFrame(trials).sort_values("val_rmse").reset_index(drop=True)
    trials_df.insert(0, "rank_by_val_rmse", np.arange(1, len(trials_df) + 1))

    # ------- pick winner (xgb vs ridge, take the smaller val_rmse) -------
    best_xgb = min(xgb_results, key=lambda r: r["val_rmse"]) if xgb_results else None
    best_ridge = min(ridge_results, key=lambda r: r["val_rmse"]) if ridge_results else None

    use_xgb = best_xgb is not None and (
        best_ridge is None or best_xgb["val_rmse"] <= best_ridge["val_rmse"]
    )

    selected = best_xgb["selected_features"] if use_xgb else best_ridge["selected_features"]

    if use_xgb:
        params = dict(best_xgb["params"])
        dtrainval = xgb.DMatrix(
            trainval_df[selected], label=y_trainval, feature_names=selected, missing=np.nan
        )
        dtest = xgb.DMatrix(test_df[selected], label=y_test, feature_names=selected, missing=np.nan)
        final_booster = xgb.train(
            params=params,
            dtrain=dtrainval,
            num_boost_round=best_xgb["best_iter"] + 1,
            evals=[(dtrainval, "trainval")],
            verbose_eval=False,
        )
        pred_train = final_booster.predict(
            xgb.DMatrix(train_df[selected], feature_names=selected, missing=np.nan)
        )
        pred_val_final = final_booster.predict(
            xgb.DMatrix(val_df[selected], feature_names=selected, missing=np.nan)
        )
        pred_trainval = final_booster.predict(dtrainval)
        pred_test = final_booster.predict(dtest)
        feature_importance = feature_importance_from_booster(final_booster, selected)
        # persist model
        model_path = out_dir / "model.json"
        final_booster.save_model(str(model_path))
        model_meta = {
            "type": "xgboost",
            "file": "model.json",
            "framework": "xgboost",
            "framework_version": xgb.__version__,
            "best_iter": int(best_xgb["best_iter"]),
            "params": {
                "max_depth": int(params["max_depth"]),
                "eta": float(params["eta"]),
                "subsample": float(params["subsample"]),
                "colsample_bytree": float(params["colsample_bytree"]),
                "min_child_weight": int(params["min_child_weight"]),
                "objective": params["objective"],
                "tree_method": params["tree_method"],
                "seed": int(params["seed"]),
            },
        }
    else:
        # ridge winner: train ridge on train + val with the chosen alpha
        ridge_final = fit_ridge(trainval_df, y_trainval, selected, best_ridge["alpha"])
        pred_train = ridge_predict(ridge_final, train_df, selected)
        pred_val_final = ridge_predict(ridge_final, val_df, selected)
        pred_trainval = ridge_predict(ridge_final, trainval_df, selected)
        pred_test = ridge_predict(ridge_final, test_df, selected)
        feature_importance = (
            pd.DataFrame(
                {"feature": selected, "importance_gain": np.abs(ridge_final["beta"][1:])}
            )
            .sort_values("importance_gain", ascending=False)
            .reset_index(drop=True)
        )
        feature_importance.insert(0, "rank", np.arange(1, len(feature_importance) + 1))
        # serialise ridge as a JSON blob alongside an XGBoost-style model.json absence
        model_path = out_dir / "model.json"
        model_path.write_text(
            json.dumps(
                {
                    "type": "ridge",
                    "alpha": float(best_ridge["alpha"]),
                    "features": list(selected),
                    "beta": ridge_final["beta"].tolist(),
                    "median": ridge_final["median"].to_dict(),
                    "mean": ridge_final["mean"].to_dict(),
                    "std": ridge_final["std"].to_dict(),
                },
                indent=2,
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )
        model_meta = {
            "type": "ridge",
            "file": "model.json",
            "framework": "numpy-closed-form-ridge",
            "framework_version": "1.0",
            "params": {"alpha": float(best_ridge["alpha"])},
        }

    # ------- CSVs -------
    test_pred = test_df[["sample_id", "sample_time", "phase", TARGET]].copy()
    test_pred["predicted_DEG_pct"] = pred_test
    test_pred["error"] = test_pred["predicted_DEG_pct"] - test_pred[TARGET]
    test_pred["abs_error"] = test_pred["error"].abs()
    test_pred.to_csv(out_dir / "test_predictions.csv", index=False)

    feature_importance.to_csv(out_dir / "feature_importance.csv", index=False)
    trials_df.to_csv(out_dir / "trials.csv", index=False)

    # ------- metadata.json (the agent contract) -------
    metrics = {
        "train": metrics_dict(y_train, pred_train),
        "validation": metrics_dict(y_val, pred_val_final),
        "trainval": metrics_dict(y_trainval, pred_trainval),
        "test": metrics_dict(y_test, pred_test),
    }

    baseline_val_rmse = float(rmse(y_val, pred_val_mean))

    metadata = {
        "phase": phase_name,
        "device": device,
        "target": TARGET,
        "model": model_meta,
        "features": {
            "names": list(selected),
            "count": len(selected),
            "missing_value_placeholder": "NaN",
            "selection_method": "top-k by |Pearson(r)| on train split",
        },
        "feature_engineering": FEATURE_ENGINEERING_SIGNATURE,
        "data": {
            "training_period": [
                str(train_df["sample_time"].min().date()),
                str(train_df["sample_time"].max().date()),
            ],
            "validation_period": [
                str(val_df["sample_time"].min().date()) if not val_df.empty else None,
                str(val_df["sample_time"].max().date()) if not val_df.empty else None,
            ],
            "test_period": [
                str(test_df["sample_time"].min().date()) if not test_df.empty else None,
                str(test_df["sample_time"].max().date()) if not test_df.empty else None,
            ],
            "n_train": int(len(train_df)),
            "n_validation": int(len(val_df)),
            "n_test": int(len(test_df)),
            "target_train_mean": float(np.mean(y_train)),
            "target_train_std": float(np.std(y_train, ddof=0)),
            "target_overall_min": float(phase_data[TARGET].min()),
            "target_overall_max": float(phase_data[TARGET].max()),
        },
        "metrics": metrics,
        "comparison_val_rmse": {
            "baseline_mean": baseline_val_rmse,
            "best_ridge": float(best_ridge["val_rmse"]) if best_ridge else None,
            "best_xgb": float(best_xgb["val_rmse"]) if best_xgb else None,
            "winner": "xgboost" if use_xgb else "ridge",
        },
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "applicability": {
            "phase": phase_name,
            "note": (
                "Apply only when the upstream phase identifier matches; "
                "the deployment agent is responsible for routing."
            ),
        },
    }

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    return {
        "phase": phase_name,
        "out_dir": str(out_dir),
        "model_type": model_meta["type"],
        "selected_features": list(selected),
        "metrics": metrics,
        "comparison": metadata["comparison_val_rmse"],
        "n_train": int(len(train_df)),
        "n_validation": int(len(val_df)),
        "n_test": int(len(test_df)),
    }


# ---------------------------------------------------------------------------
# Top-level driver: one sub-task per phase
# ---------------------------------------------------------------------------


def main():
    data, feature_cols = load_data()
    phases = sorted(p for p in data["phase"].dropna().unique())

    overall = {
        "feature_engineering": FEATURE_ENGINEERING_SIGNATURE,
        "feature_pool_size": len(feature_cols),
        "phases": [],
    }

    for phase in phases:
        phase_data = data[data["phase"] == phase].copy()
        if len(phase_data) < 5:
            print(f"[skip] phase={phase}: only {len(phase_data)} samples")
            continue
        phase_dir = OUT / phase
        result = train_phase_model(phase, phase_data, feature_cols, phase_dir)
        overall["phases"].append(result)
        print(
            f"[done] phase={phase}  model={result['model_type']}  "
            f"n=({result['n_train']}/{result['n_validation']}/{result['n_test']})  "
            f"test_rmse={result['metrics']['test']['rmse']:.4f}  "
            f"test_mape%={result['metrics']['test']['mape_pct']:.2f}"
        )

    (OUT / "overall_summary.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(json.dumps(overall, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    os.environ["PYTHONHASHSEED"] = "42"
    main()
