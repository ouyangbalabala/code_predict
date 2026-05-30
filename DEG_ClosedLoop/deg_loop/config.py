"""Central configuration for the DEG closed-loop system.

Everything is path-relative to this file so the package runs regardless of the
caller's working directory. Runtime state (sample stores, trained models, logs)
lives under `runtime/` and is git-ignored.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------
PKG_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = PKG_ROOT.parent                  # DEG_ClosedLoop/
CODE_ROOT: Path = PROJECT_ROOT.parent                 # code_predict/
PREDICTION_ROOT: Path = CODE_ROOT / "DEG_Prediction"

# Raw data sources (reused from the existing DEG_Prediction project).
PROCESS_FILE: Path = PREDICTION_ROOT / "ZCP14历史数据.xlsx"
PROCESS_FILE_FALLBACK: Path = PREDICTION_ROOT / "ZCP14.xlsx"
LAB_FILE: Path = PREDICTION_ROOT / "DEGResult.xlsx"

# Runtime state produced by the closed loop.
RUNTIME: Path = PROJECT_ROOT / "runtime"
SAMPLE_STORE_DIR: Path = RUNTIME / "sample_store"      # one csv per phase
MODELS_DIR: Path = RUNTIME / "models"                  # one folder per phase
LOG_DIR: Path = RUNTIME / "logs"
STATE_FILE: Path = RUNTIME / "state.json"
PHASE_DEFS_FILE: Path = RUNTIME / "phase_definitions.json"
PREDICTION_LOG: Path = LOG_DIR / "predictions.jsonl"
EVENT_LOG: Path = LOG_DIR / "events.jsonl"

# Cache of the parsed process dataframe (parquet) to avoid re-reading the 11MB
# Excel on every CLI call.
PROCESS_CACHE: Path = RUNTIME / "process_cache.parquet"

# ---------------------------------------------------------------------------
# Process variable schema (mirrors DEG_Prediction/scripts/build_deg_dataset.py)
# ---------------------------------------------------------------------------
PROCESS_COLUMNS = [
    "process_time",
    "feed_flow",
    "molar_ratio",
    "ester1_temp",
    "ester1_pressure",
    "ester1_level",
    "ester2_temp",
    "ester2_pressure",
    "ester2_level",
    "prepoly1_temp",
    "prepoly1_pressure",
    "prepoly1_level",
    "prepoly2_temp",
    "prepoly2_pressure",
    "prepoly2_level",
    "final_pressure",
    "final_level",
]
PROCESS_VARS = PROCESS_COLUMNS[1:]

TARGET = "target_DEG_pct"
DEVICE = "ZCP14"

# ---------------------------------------------------------------------------
# Feature engineering signature (identical to the offline pipeline so models
# trained here are interchangeable with DEG_Prediction outputs).
# ---------------------------------------------------------------------------
LAG_HOURS = [1, 2, 4, 8]
WINDOW_HOURS = [1, 2, 4, 8]
WINDOW_STATS = ["mean", "std", "min", "max"]
SEQ_HOURS = 8
FREQ_MINUTES = 5
SEQ_STEPS = SEQ_HOURS * 60 // FREQ_MINUTES + 1         # 97
NEAREST_TOLERANCE_MIN = 3

FEATURE_ENGINEERING_SIGNATURE = {
    "version": "v1",
    "freq_minutes": FREQ_MINUTES,
    "seq_hours": SEQ_HOURS,
    "lag_hours": LAG_HOURS,
    "window_hours": WINDOW_HOURS,
    "window_stats": WINDOW_STATS,
    "nearest_tolerance_min": NEAREST_TOLERANCE_MIN,
    "feature_prefixes": ["now_", "lag_<h>h_", "win_<h>h_<var>_<stat>"],
}

# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------
DEG_SPEC_TARGET = 1.30
DEG_SPEC_TOL = 0.05

# Sample-count thresholds that decide which model family to use for a phase.
# (see deg_loop/model_selector.py)
MODEL_TIERS = {
    "baseline_max": 8,     # n < 8           -> mean/persistence baseline
    "ridge_max": 30,       # 8  <= n < 30    -> (bayesian) ridge
    "xgb_small_max": 80,   # 30 <= n < 80    -> shallow xgboost
    # n >= 80 -> full xgboost grid (+ optional GPR)
}

# Deviation / drift decision thresholds (see deg_loop/drift.py).
DRIFT = {
    # |pred - actual| above this (absolute DEG %) is a "large" single deviation.
    "abs_residual_warn": 2 * DEG_SPEC_TOL,        # 0.10
    # rolling window length for drift statistics
    "rolling_window": 8,
    # rolling MAPE above (historical test MAPE * this factor) => model drift
    "mape_drift_factor": 2.5,
    # Mahalanobis-ish envelope: feed_flow this far (in train std) outside the
    # phase centroid => possible novelty / wrong phase.
    "envelope_z": 4.0,
    # consecutive large residuals before we escalate from "outlier" to "drift"
    "consecutive_for_drift": 3,
}


def ensure_runtime_dirs() -> None:
    for d in [RUNTIME, SAMPLE_STORE_DIR, MODELS_DIR, LOG_DIR]:
        d.mkdir(parents=True, exist_ok=True)
