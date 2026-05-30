"""Single-sample feature builder.

This is the "online bridge": given a sample_time and the process history, it
reconstructs exactly the same wide feature row (now_* / lag_* / win_*) that the
offline pipeline (`DEG_Prediction/scripts/build_deg_dataset.py`) produces, so a
model trained offline can score a freshly-sampled point in production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _nearest_row(process_sorted: pd.DataFrame, t: pd.Timestamp, tol_min: int):
    """Nearest process row to `t` within tolerance; returns (Series|None, gap_min)."""
    idx = pd.Index(process_sorted["process_time"]).get_indexer([t], method="nearest")[0]
    if idx < 0:
        return None, None
    row = process_sorted.iloc[idx]
    gap = abs((row["process_time"] - t).total_seconds()) / 60.0
    if gap > tol_min:
        return None, gap
    return row, gap


def build_feature_row(
    sample_time: pd.Timestamp,
    process: pd.DataFrame,
    *,
    tol_min: int = config.NEAREST_TOLERANCE_MIN,
) -> dict:
    """Build the full wide feature dict for one sample_time.

    Parameters
    ----------
    sample_time : pd.Timestamp
        Lab sampling time to score.
    process : pd.DataFrame
        Process data containing at least the 8h before `sample_time`
        (columns = config.PROCESS_COLUMNS). Does NOT need to be pre-indexed.

    Returns
    -------
    dict with keys:
        now_<var>, lag_<h>h_<var>, win_<h>h_<var>_<stat>,
        plus coverage fields nearest_process_gap_min / lag_*_gap_min /
        win_*_count / sequence_8h_full.
    """
    sample_time = pd.Timestamp(sample_time)
    variables = config.PROCESS_VARS
    proc = process.sort_values("process_time").reset_index(drop=True)
    proc_indexed = proc.set_index("process_time").sort_index()

    feat: dict = {}

    current_row, nearest_gap = _nearest_row(proc, sample_time, tol_min)
    feat["nearest_process_gap_min"] = nearest_gap
    if current_row is None:
        # No process reading near the sample; caller should treat as unusable.
        feat["_usable"] = False
        return feat
    feat["_usable"] = True

    for var in variables:
        feat[f"now_{var}"] = current_row[var]

    for lag_h in config.LAG_HOURS:
        target_time = sample_time - pd.Timedelta(hours=lag_h)
        lag_vals, lag_gap = _nearest_row(proc, target_time, tol_min)
        feat[f"lag_{lag_h}h_gap_min"] = lag_gap
        for var in variables:
            feat[f"lag_{lag_h}h_{var}"] = lag_vals[var] if lag_vals is not None else np.nan

    for win_h in config.WINDOW_HOURS:
        start_time = sample_time - pd.Timedelta(hours=win_h)
        window = proc_indexed.loc[
            (proc_indexed.index > start_time) & (proc_indexed.index <= sample_time),
            variables,
        ]
        feat[f"win_{win_h}h_count"] = int(len(window))
        for var in variables:
            s = window[var]
            feat[f"win_{win_h}h_{var}_mean"] = s.mean()
            feat[f"win_{win_h}h_{var}_std"] = s.std(ddof=0)
            feat[f"win_{win_h}h_{var}_min"] = s.min()
            feat[f"win_{win_h}h_{var}_max"] = s.max()

    expected_times = pd.date_range(
        sample_time - pd.Timedelta(hours=config.SEQ_HOURS),
        sample_time,
        freq=f"{config.FREQ_MINUTES}min",
    )
    seq = proc_indexed.reindex(expected_times)
    feat["sequence_8h_full"] = bool(
        len(seq) == config.SEQ_STEPS and not seq[variables].isna().any().any()
    )

    # JSON-friendly: turn NaN into None.
    for k, v in list(feat.items()):
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            feat[k] = None
    return feat


def feature_column_names() -> list[str]:
    """All feature column names produced by build_feature_row (model inputs)."""
    cols: list[str] = []
    for var in config.PROCESS_VARS:
        cols.append(f"now_{var}")
    for lag_h in config.LAG_HOURS:
        for var in config.PROCESS_VARS:
            cols.append(f"lag_{lag_h}h_{var}")
    for win_h in config.WINDOW_HOURS:
        for var in config.PROCESS_VARS:
            for stat in config.WINDOW_STATS:
                cols.append(f"win_{win_h}h_{var}_{stat}")
    return cols
