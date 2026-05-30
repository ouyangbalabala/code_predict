"""Load and cache the raw ZCP14 process data and DEG lab data.

The process Excel is ~11 MB; parsing it every CLI call would be slow, so we
cache a parsed parquet under runtime/ and refresh it only when the source file
is newer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _read_process_excel(path) -> pd.DataFrame:
    frames = []
    xls = pd.ExcelFile(path)
    for sheet in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet, header=[0, 1])
        if df.shape[1] < len(config.PROCESS_COLUMNS):
            raise ValueError(
                f"{path.name}/{sheet} has {df.shape[1]} columns; "
                f"expected at least {len(config.PROCESS_COLUMNS)}"
            )
        # Keep the common 17 process columns (drop any extra trailing column,
        # e.g. ZCP14历史数据.xlsx's VI18020) so the feature signature is stable.
        df = df.iloc[:, : len(config.PROCESS_COLUMNS)].copy()
        df.columns = config.PROCESS_COLUMNS
        df["process_time"] = pd.to_datetime(df["process_time"], errors="coerce")
        for col in config.PROCESS_VARS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        frames.append(df.dropna(subset=["process_time"]))
    out = pd.concat(frames, ignore_index=True).sort_values("process_time")
    out = out.drop_duplicates(subset=["process_time"], keep="last")
    return out.reset_index(drop=True)


def load_process(use_cache: bool = True) -> pd.DataFrame:
    """Return the full process dataframe, cached as parquet for speed."""
    config.ensure_runtime_dirs()
    src = config.PROCESS_FILE if config.PROCESS_FILE.exists() else config.PROCESS_FILE_FALLBACK
    cache = config.PROCESS_CACHE
    if (
        use_cache
        and cache.exists()
        and cache.stat().st_mtime >= src.stat().st_mtime
    ):
        df = pd.read_parquet(cache)
        df["process_time"] = pd.to_datetime(df["process_time"], errors="coerce")
        return df
    df = _read_process_excel(src)
    try:
        df.to_parquet(cache, index=False)
    except Exception:
        pass  # parquet cache is best-effort
    return df


def load_lab() -> pd.DataFrame:
    """Return ZCP14 lab samples with a parsed sample_time and DEG target."""
    lab = pd.read_excel(config.LAB_FILE, sheet_name="Sheet0", header=1)
    lab["sample_time"] = pd.to_datetime(lab["取样时间"], errors="coerce")
    lab["lab_time"] = pd.to_datetime(lab["化验时间"], errors="coerce")
    lab["target_DEG_pct"] = pd.to_numeric(lab["二甘醇(%)"], errors="coerce")
    lab["device"] = lab["装置号"].astype(str).str.strip()
    lab = lab[
        (lab["device"].str.upper() == config.DEVICE)
        & lab["sample_time"].notna()
        & lab["target_DEG_pct"].notna()
    ].copy()
    keep = ["device", "sample_time", "lab_time", "target_DEG_pct"]
    return lab[keep].sort_values("sample_time").reset_index(drop=True)
