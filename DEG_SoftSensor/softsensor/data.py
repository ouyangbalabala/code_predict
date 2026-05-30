"""Data preparation for the DEG soft-sensor research project.

Produces three aligned views from the raw ZCP14 process + lab files:

1. Labeled wide table   - now_/lag_/win_ features per lab sample (classical baselines).
2. Labeled sequences    - 97-step x 16-var 8h history per lab sample (deep models).
3. Unlabeled windows    - 8h sequences anchored across the whole timeline, no label,
                          for self-supervised pretraining.

Every labeled / unlabeled window also carries a rule-based operating-regime label
(see config.regime_of) and a scalar "regime descriptor" used by the Condition-FiLM head.

This module is intentionally self-contained (does not import DEG_Prediction code) so
the research repo is a standalone, reproducible artifact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Raw loaders
# ---------------------------------------------------------------------------
def load_process() -> pd.DataFrame:
    """Load 5-min process data (17 cols), preferring the longer history file."""
    src = C.HISTORY_PROCESS_FILE if C.HISTORY_PROCESS_FILE.exists() else C.PROCESS_FILE
    frames = []
    xls = pd.ExcelFile(src)
    for sheet in xls.sheet_names:
        df = pd.read_excel(src, sheet_name=sheet, header=[0, 1])
        if df.shape[1] < len(C.PROCESS_COLUMNS):
            raise ValueError(
                f"{src.name}/{sheet}: {df.shape[1]} cols, need >= {len(C.PROCESS_COLUMNS)}"
            )
        df = df.iloc[:, : len(C.PROCESS_COLUMNS)].copy()
        df.columns = C.PROCESS_COLUMNS
        df["process_time"] = pd.to_datetime(df["process_time"], errors="coerce")
        for col in C.PROCESS_VARS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        frames.append(df.dropna(subset=["process_time"]))
    proc = pd.concat(frames, ignore_index=True).sort_values("process_time")
    proc = proc.drop_duplicates(subset=["process_time"], keep="last")
    return proc.reset_index(drop=True)


def load_lab() -> pd.DataFrame:
    """Load ZCP14 DEG lab results."""
    lab = pd.read_excel(C.LAB_FILE, sheet_name="Sheet0", header=1)
    lab["sample_time"] = pd.to_datetime(lab["取样时间"], errors="coerce")
    lab["lab_time"] = pd.to_datetime(lab["化验时间"], errors="coerce")
    lab[C.TARGET] = pd.to_numeric(lab["二甘醇(%)"], errors="coerce")
    lab["device"] = lab["装置号"].astype(str).str.strip()
    lab = lab[
        (lab["device"].str.upper() == "ZCP14")
        & lab["sample_time"].notna()
        & lab[C.TARGET].notna()
    ].copy()
    return lab[["device", "sample_time", "lab_time", C.TARGET]].sort_values(
        "sample_time"
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Window / feature builders
# ---------------------------------------------------------------------------
def _nearest(proc_idx: pd.DataFrame, t: pd.Timestamp, tol_min: int):
    idx = proc_idx.index.get_indexer([t], method="nearest")[0]
    if idx < 0:
        return None, None
    row = proc_idx.iloc[idx]
    gap = abs((row.name - t).total_seconds()) / 60.0
    if gap > tol_min:
        return None, gap
    return row, gap


def _regime_descriptor(window: pd.DataFrame) -> dict:
    """Scalar descriptors of an 8h window used for regime labelling + FiLM."""
    feed = window["feed_flow"]
    return {
        "feed_mean": float(feed.mean()),
        "feed_std": float(feed.std(ddof=0)),
        "ester1_temp_mean": float(window["ester1_temp"].mean()),
        "final_pressure_mean": float(window["final_pressure"].mean()),
    }


def build_sequence(proc_idx: pd.DataFrame, sample_time: pd.Timestamp):
    """Return (97x16 array, is_full, descriptor) for the 8h window ending at sample_time."""
    expected = pd.date_range(
        sample_time - pd.Timedelta(hours=C.SEQ_HOURS),
        sample_time,
        freq=f"{C.FREQ_MINUTES}min",
    )
    seq = proc_idx.reindex(expected)[C.PROCESS_VARS]
    is_full = len(seq) == C.SEQ_STEPS and not seq.isna().any().any()
    desc = _regime_descriptor(seq) if is_full else None
    return seq.to_numpy(dtype=np.float32), is_full, desc


def build_wide_features(proc: pd.DataFrame, proc_idx: pd.DataFrame, sample_time: pd.Timestamp):
    """now_/lag_/win_ tabular features for one sample (mirrors DEG_Prediction)."""
    feats: dict[str, float] = {}
    cur, gap = _nearest(proc_idx, sample_time, C.NEAREST_TOL_MIN)
    if cur is None:
        return None, gap
    for v in C.PROCESS_VARS:
        feats[f"now_{v}"] = float(cur[v])
    for lag_h in C.LAG_HOURS:
        lr, _ = _nearest(proc_idx, sample_time - pd.Timedelta(hours=lag_h), C.NEAREST_TOL_MIN)
        for v in C.PROCESS_VARS:
            feats[f"lag_{lag_h}h_{v}"] = float(lr[v]) if lr is not None else np.nan
    for win_h in C.WINDOW_HOURS:
        start = sample_time - pd.Timedelta(hours=win_h)
        w = proc_idx.loc[(proc_idx.index > start) & (proc_idx.index <= sample_time), C.PROCESS_VARS]
        for v in C.PROCESS_VARS:
            s = w[v]
            feats[f"win_{win_h}h_{v}_mean"] = float(s.mean())
            feats[f"win_{win_h}h_{v}_std"] = float(s.std(ddof=0))
            feats[f"win_{win_h}h_{v}_min"] = float(s.min())
            feats[f"win_{win_h}h_{v}_max"] = float(s.max())
    return feats, gap


# ---------------------------------------------------------------------------
# Bundled dataset
# ---------------------------------------------------------------------------
@dataclass
class SoftSensorDataset:
    # labeled
    wide: pd.DataFrame                      # [n_labeled, wide_feats + meta]
    seq: np.ndarray                         # [n_full_seq, 97, 16]
    y: np.ndarray                           # [n_full_seq]
    regime: np.ndarray                      # [n_full_seq] str labels
    descriptor: np.ndarray                  # [n_full_seq, n_desc]
    sample_time: np.ndarray                 # [n_full_seq] datetime64
    # unlabeled
    unlabeled_seq: np.ndarray               # [n_unlab, 97, 16]
    unlabeled_regime: np.ndarray            # [n_unlab]
    unlabeled_descriptor: np.ndarray        # [n_unlab, n_desc]
    # metadata
    feature_names: list[str] = field(default_factory=list)
    descriptor_names: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def build_dataset(unlabeled_stride_min: int = 60, verbose: bool = True) -> SoftSensorDataset:
    """Build the full labeled + unlabeled dataset.

    unlabeled_stride_min: spacing between unlabeled window anchors (minutes).
        60 → one window per hour (~6.5k windows over 6 months).
    """
    proc = load_process()
    lab = load_lab()
    proc_idx = proc.set_index("process_time").sort_index()
    desc_names = ["feed_mean", "feed_std", "ester1_temp_mean", "final_pressure_mean"]

    # ----- labeled -----
    wide_rows, seq_list, y_list, reg_list, desc_list, st_list = [], [], [], [], [], []
    n_matched = n_dropped = 0
    for _, r in lab.iterrows():
        t = r["sample_time"]
        feats, gap = build_wide_features(proc, proc_idx, t)
        if feats is None:
            n_dropped += 1
            continue
        n_matched += 1
        seq, is_full, desc = build_sequence(proc_idx, t)
        sample_id = f"ZCP14_{t.strftime('%Y%m%d_%H%M')}"
        row = {"sample_id": sample_id, "sample_time": t, C.TARGET: float(r[C.TARGET]),
               "nearest_gap_min": gap, "sequence_full": is_full}
        if is_full:
            reg = C.regime_of(desc["feed_mean"])
            row["regime"] = reg
            for k in desc_names:
                row[f"desc_{k}"] = desc[k]
            seq_list.append(seq)
            y_list.append(float(r[C.TARGET]))
            reg_list.append(reg)
            desc_list.append([desc[k] for k in desc_names])
            st_list.append(np.datetime64(t))
        else:
            row["regime"] = "incomplete_history"
        row.update(feats)
        wide_rows.append(row)

    wide = pd.DataFrame(wide_rows).sort_values("sample_time").reset_index(drop=True)
    meta_cols = {"sample_id", "sample_time", C.TARGET, "nearest_gap_min",
                 "sequence_full", "regime"} | {c for c in wide.columns if c.startswith("desc_")}
    feature_names = [c for c in wide.columns if c not in meta_cols]

    # ----- unlabeled -----
    labeled_times = set(pd.to_datetime(st_list))
    t0 = proc_idx.index.min() + pd.Timedelta(hours=C.SEQ_HOURS)
    t1 = proc_idx.index.max()
    anchors = pd.date_range(t0, t1, freq=f"{unlabeled_stride_min}min")
    u_seq, u_reg, u_desc = [], [], []
    for t in anchors:
        # avoid leakage: skip anchors whose 8h window overlaps a labeled sample window
        if any(abs((t - lt).total_seconds()) < C.SEQ_HOURS * 3600 for lt in labeled_times):
            continue
        seq, is_full, desc = build_sequence(proc_idx, t)
        if not is_full:
            continue
        u_seq.append(seq)
        u_reg.append(C.regime_of(desc["feed_mean"]))
        u_desc.append([desc[k] for k in desc_names])

    ds = SoftSensorDataset(
        wide=wide,
        seq=np.asarray(seq_list, dtype=np.float32),
        y=np.asarray(y_list, dtype=np.float32),
        regime=np.asarray(reg_list, dtype=object),
        descriptor=np.asarray(desc_list, dtype=np.float32),
        sample_time=np.asarray(st_list, dtype="datetime64[ns]"),
        unlabeled_seq=np.asarray(u_seq, dtype=np.float32),
        unlabeled_regime=np.asarray(u_reg, dtype=object),
        unlabeled_descriptor=np.asarray(u_desc, dtype=np.float32),
        feature_names=feature_names,
        descriptor_names=desc_names,
        meta={
            "n_lab_total": int(len(lab)),
            "n_lab_matched": int(n_matched),
            "n_lab_dropped_no_process": int(n_dropped),
            "n_lab_full_seq": int(len(seq_list)),
            "n_unlabeled": int(len(u_seq)),
            "unlabeled_stride_min": int(unlabeled_stride_min),
            "process_range": [str(proc_idx.index.min()), str(proc_idx.index.max())],
            "seq_shape": [C.SEQ_STEPS, len(C.PROCESS_VARS)],
        },
    )
    if verbose:
        print_summary(ds)
    return ds


def print_summary(ds: SoftSensorDataset) -> None:
    m = ds.meta
    print("=== SoftSensorDataset ===")
    for k, v in m.items():
        print(f"  {k:28s}: {v}")
    print(f"  wide shape                  : {ds.wide.shape}  ({len(ds.feature_names)} features)")
    print(f"  labeled seq                 : {ds.seq.shape}")
    print(f"  unlabeled seq               : {ds.unlabeled_seq.shape}")
    import collections
    print(f"  labeled regime dist         : {dict(collections.Counter(ds.regime))}")
    print(f"  unlabeled regime dist       : {dict(collections.Counter(ds.unlabeled_regime))}")
    if len(ds.y):
        print(f"  y: n={len(ds.y)} mean={ds.y.mean():.4f} std={ds.y.std():.4f} "
              f"min={ds.y.min():.3f} max={ds.y.max():.3f}")


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------
def cache_path(stride_min: int) -> Path:
    return C.CACHE_DIR / f"dataset_stride{stride_min}.npz"


def save_dataset(ds: SoftSensorDataset, stride_min: int) -> Path:
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = cache_path(stride_min)
    np.savez_compressed(
        p,
        wide_values=ds.wide.to_numpy(dtype=object),
        wide_columns=np.asarray(list(ds.wide.columns), dtype=object),
        seq=ds.seq, y=ds.y, regime=ds.regime, descriptor=ds.descriptor,
        sample_time=ds.sample_time,
        unlabeled_seq=ds.unlabeled_seq, unlabeled_regime=ds.unlabeled_regime,
        unlabeled_descriptor=ds.unlabeled_descriptor,
        feature_names=np.asarray(ds.feature_names, dtype=object),
        descriptor_names=np.asarray(ds.descriptor_names, dtype=object),
        meta=np.asarray([repr(ds.meta)], dtype=object),
    )
    return p


def load_cached(stride_min: int) -> SoftSensorDataset:
    p = cache_path(stride_min)
    z = np.load(p, allow_pickle=True)
    wide = pd.DataFrame(z["wide_values"], columns=list(z["wide_columns"]))
    return SoftSensorDataset(
        wide=wide, seq=z["seq"], y=z["y"].astype(np.float32), regime=z["regime"],
        descriptor=z["descriptor"], sample_time=z["sample_time"],
        unlabeled_seq=z["unlabeled_seq"], unlabeled_regime=z["unlabeled_regime"],
        unlabeled_descriptor=z["unlabeled_descriptor"],
        feature_names=list(z["feature_names"]), descriptor_names=list(z["descriptor_names"]),
        meta=eval(z["meta"][0]),
    )
