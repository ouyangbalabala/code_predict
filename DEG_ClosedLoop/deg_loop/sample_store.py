"""Per-phase sample library.

Each identified, labelled sample (full feature row + actual DEG + timestamps)
is appended to runtime/sample_store/<phase>.csv. The trainer reads these CSVs;
the model selector reads the counts.
"""

from __future__ import annotations

import pandas as pd

from . import config, features

META_COLS = ["sample_id", "sample_time", "phase", "target_DEG_pct",
             "nearest_process_gap_min", "sequence_8h_full"]


def _path(phase: str):
    return config.SAMPLE_STORE_DIR / f"{phase}.csv"


def append_sample(phase: str, sample_id: str, sample_time, target_DEG_pct: float,
                  feature_row: dict) -> int:
    """Append one labelled sample to a phase store. Returns new sample count."""
    config.ensure_runtime_dirs()
    record = {
        "sample_id": sample_id,
        "sample_time": str(sample_time),
        "phase": phase,
        "target_DEG_pct": float(target_DEG_pct),
        "nearest_process_gap_min": feature_row.get("nearest_process_gap_min"),
        "sequence_8h_full": feature_row.get("sequence_8h_full"),
    }
    for col in features.feature_column_names():
        record[col] = feature_row.get(col)

    path = _path(phase)
    df_new = pd.DataFrame([record])
    if path.exists():
        existing = pd.read_csv(path)
        # idempotent: don't double-insert the same sample_id
        existing = existing[existing["sample_id"] != sample_id]
        df = pd.concat([existing, df_new], ignore_index=True)
    else:
        df = df_new
    df = df.sort_values("sample_time").reset_index(drop=True)
    df.to_csv(path, index=False)
    return len(df)


def load_phase(phase: str) -> pd.DataFrame:
    path = _path(phase)
    if not path.exists():
        return pd.DataFrame(columns=META_COLS + features.feature_column_names())
    df = pd.read_csv(path)
    df["sample_time"] = pd.to_datetime(df["sample_time"], errors="coerce")
    return df.sort_values("sample_time").reset_index(drop=True)


def count(phase: str) -> int:
    df = load_phase(phase)
    return len(df)


def all_counts() -> dict:
    counts = {}
    if not config.SAMPLE_STORE_DIR.exists():
        return counts
    for p in sorted(config.SAMPLE_STORE_DIR.glob("*.csv")):
        counts[p.stem] = len(pd.read_csv(p))
    return counts
