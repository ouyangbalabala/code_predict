"""Global paths and constants for the soft-sensor research project.

Raw data is read from the sibling DEG_Prediction project so we keep a single
source of truth; cached/derived artifacts live inside this project.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Filesystem
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
CODE_ROOT: Path = PROJECT_ROOT.parent
PREDICTION_ROOT: Path = CODE_ROOT / "DEG_Prediction"

# Raw source files (shared with DEG_Prediction).
PROCESS_FILE: Path = PREDICTION_ROOT / "ZCP14.xlsx"
HISTORY_PROCESS_FILE: Path = PREDICTION_ROOT / "ZCP14历史数据.xlsx"
LAB_FILE: Path = PREDICTION_ROOT / "DEGResult.xlsx"

CACHE_DIR: Path = PROJECT_ROOT / "data" / "cache"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

# ---------------------------------------------------------------------------
# Process schema (17 common variables, VI18020 excluded for consistency)
# ---------------------------------------------------------------------------
PROCESS_COLUMNS: list[str] = [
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
PROCESS_VARS: list[str] = PROCESS_COLUMNS[1:]  # 16 numeric process variables

TARGET: str = "target_DEG_pct"

# ---------------------------------------------------------------------------
# Feature engineering (mirrors DEG_Prediction so wide-feature baselines match)
# ---------------------------------------------------------------------------
LAG_HOURS: list[int] = [1, 2, 4, 8]
WINDOW_HOURS: list[int] = [1, 2, 4, 8]
WINDOW_STATS: list[str] = ["mean", "std", "min", "max"]
SEQ_HOURS: int = 8
FREQ_MINUTES: int = 5
SEQ_STEPS: int = SEQ_HOURS * 60 // FREQ_MINUTES + 1  # 97
NEAREST_TOL_MIN: int = 3

# ---------------------------------------------------------------------------
# Operating-regime definition (rule-based on 1h-mean feed_flow, kg/h).
# Thresholds chosen from the data audit; override in experiments if needed.
# ---------------------------------------------------------------------------
REGIME_THRESHOLDS = {
    "shutdown": (None, 5000.0),
    "low_rate": (5000.0, 35000.0),
    "reduced_rate": (35000.0, 47000.0),
    "high_stable": (47000.0, None),
}


def regime_of(feed_flow_1h_mean: float) -> str:
    """Map a 1h-mean feed flow to a coarse operating regime label."""
    if feed_flow_1h_mean is None or feed_flow_1h_mean != feed_flow_1h_mean:  # NaN
        return "unknown"
    for name, (lo, hi) in REGIME_THRESHOLDS.items():
        lo_ok = lo is None or feed_flow_1h_mean >= lo
        hi_ok = hi is None or feed_flow_1h_mean < hi
        if lo_ok and hi_ok:
            return name
    return "unknown"


# DEG spec band (for spec-aware reporting).
SPEC_TARGET: float = 1.30
SPEC_TOL: float = 0.05
