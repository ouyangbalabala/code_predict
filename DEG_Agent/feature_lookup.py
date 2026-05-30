"""Helpers for fetching feature rows from the curated DEG_NN_Dataset.

In production the Agent will receive features computed by an upstream feature
service (which mirrors `DEG_Prediction/scripts/build_deg_dataset.py`). For this
demo / regression test, we just look up known samples in `Wide_Model_Data`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

import config


def load_wide_table(dataset_file: Path | None = None) -> pd.DataFrame:
    path = dataset_file or config.DATASET_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"DEG_NN_Dataset.xlsx not found at {path}. "
            "Run DEG_Prediction/scripts/build_deg_dataset.py first."
        )
    wide = pd.read_excel(path, sheet_name="Wide_Model_Data")
    wide["sample_time"] = pd.to_datetime(wide["sample_time"], errors="coerce")
    wide["lab_time"] = pd.to_datetime(wide["lab_time"], errors="coerce")
    return wide


def row_to_feature_dict(row: pd.Series) -> dict:
    """Convert a Wide_Model_Data row to a JSON-friendly feature dict."""
    out: dict = {}
    for k, v in row.to_dict().items():
        if isinstance(v, pd.Timestamp):
            out[k] = v.strftime("%Y-%m-%d %H:%M:%S")
        elif pd.isna(v):
            out[k] = None
        else:
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                out[k] = v
    return out


def pick_samples(
    wide: pd.DataFrame,
    phase: str | None = None,
    n: int = 1,
    *,
    split: str = "test",
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> list[pd.Series]:
    """Return up to `n` rows from a given split of `phase`.

    The split is computed **inside** the requested phase chronologically by
    `sample_time`, matching the per-phase split used by
    `DEG_Prediction/scripts/run_deg_xgboost_analysis.py:train_phase_model()`.
    This way callers can ask for "test samples of the stable phase" even
    though Wide_Model_Data's global `split_chrono` column does not align.
    """
    subset = wide if not phase else wide[wide["phase"] == phase]
    subset = subset.sort_values("sample_time").reset_index(drop=True)
    m = len(subset)
    if m == 0:
        return []
    train_end = max(1, int(ratios[0] * m))
    val_end = max(train_end + 1, int((ratios[0] + ratios[1]) * m))
    val_end = min(val_end, m - 1) if m > 1 else 1

    if split == "train":
        rows = subset.iloc[:train_end]
    elif split == "validation":
        rows = subset.iloc[train_end:val_end]
    else:  # test (default) or anything else
        rows = subset.iloc[val_end:]
    return [rows.iloc[i] for i in range(min(n, len(rows)))]


def process_summary(feature_row: dict, max_items: int = 12) -> dict:
    """Pull out a handful of operator-friendly process readings (now_*)."""
    summary = {}
    for k, v in feature_row.items():
        if not k.startswith("now_"):
            continue
        if v is None:
            continue
        summary[k.removeprefix("now_")] = v
        if len(summary) >= max_items:
            break
    return summary
