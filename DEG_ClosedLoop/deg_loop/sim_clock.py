"""Simulation clock: replay ZCP14 lab samples in chronological order.

This is the data source behind the "simulated sampling agent". It walks the
lab samples (DEGResult.xlsx) by sample_time, and for each one yields:

  - the sample_time + actual DEG (the value the lab eventually reports)
  - the 8h process history before sample_time (so features can be rebuilt)

State (which samples have already been "pulled") is persisted in
runtime/state.json so the loop can be advanced one tick at a time from the CLI
(the way a Claude subagent would drive it).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Optional

import pandas as pd

from . import config, dataio


@dataclass
class Tick:
    index: int
    sample_id: str
    sample_time: str
    actual_DEG_pct: float
    has_process_history: bool
    process_window_rows: int


def _load_state() -> dict:
    if config.STATE_FILE.exists():
        return json.loads(config.STATE_FILE.read_text(encoding="utf-8"))
    return {"cursor": 0}


def _save_state(state: dict) -> None:
    config.ensure_runtime_dirs()
    config.STATE_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def eligible_samples() -> pd.DataFrame:
    """Lab samples that have at least some process history we can use.

    Samples whose sample_time falls before the process data starts are dropped
    (they cannot be featurised), but we report how many were dropped so the
    coverage is never silently lost.
    """
    lab = dataio.load_lab()
    process = dataio.load_process()
    p_start = process["process_time"].min()
    p_end = process["process_time"].max()
    mask = (lab["sample_time"] >= p_start) & (lab["sample_time"] <= p_end)
    elig = lab[mask].copy().reset_index(drop=True)
    elig["sample_id"] = elig["sample_time"].dt.strftime("ZCP14_%Y%m%d_%H%M")
    elig.attrs["dropped_before_process"] = int((lab["sample_time"] < p_start).sum())
    elig.attrs["dropped_after_process"] = int((lab["sample_time"] > p_end).sum())
    elig.attrs["process_start"] = str(p_start)
    elig.attrs["process_end"] = str(p_end)
    return elig


def process_window(sample_time: pd.Timestamp, process: pd.DataFrame) -> pd.DataFrame:
    """The (8h + small margin) process slice needed to featurise one sample."""
    sample_time = pd.Timestamp(sample_time)
    start = sample_time - pd.Timedelta(hours=config.SEQ_HOURS + 1)
    return process[
        (process["process_time"] >= start) & (process["process_time"] <= sample_time)
    ].copy()


def peek(index: int) -> Optional[dict]:
    """Return the full tick payload for a given sample index (no state change)."""
    elig = eligible_samples()
    if index < 0 or index >= len(elig):
        return None
    process = dataio.load_process()
    row = elig.iloc[index]
    win = process_window(row["sample_time"], process)
    return {
        "index": index,
        "sample_id": row["sample_id"],
        "sample_time": row["sample_time"],
        "actual_DEG_pct": float(row["target_DEG_pct"]),
        "process_window": win,
    }


def total_ticks() -> int:
    return len(eligible_samples())


def next_tick(advance: bool = True) -> Optional[Tick]:
    """Get the next un-pulled sample. If advance, persist the cursor forward."""
    state = _load_state()
    cursor = int(state.get("cursor", 0))
    payload = peek(cursor)
    if payload is None:
        return None
    if advance:
        state["cursor"] = cursor + 1
        _save_state(state)
    win = payload["process_window"]
    return Tick(
        index=cursor,
        sample_id=payload["sample_id"],
        sample_time=str(payload["sample_time"]),
        actual_DEG_pct=payload["actual_DEG_pct"],
        has_process_history=len(win) > 0,
        process_window_rows=len(win),
    )


def reset() -> None:
    _save_state({"cursor": 0})


def status() -> dict:
    state = _load_state()
    elig = eligible_samples()
    return {
        "cursor": int(state.get("cursor", 0)),
        "total": len(elig),
        "remaining": max(0, len(elig) - int(state.get("cursor", 0))),
        "dropped_before_process": elig.attrs.get("dropped_before_process"),
        "process_start": elig.attrs.get("process_start"),
        "process_end": elig.attrs.get("process_end"),
    }
