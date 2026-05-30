"""Closed-loop orchestration: process one simulated sample end-to-end.

A single tick performs the full loop:

    取数(sim_clock) -> 构造特征(features) -> 识别工况(phase_rules)
        -> [若已有模型] 预测 + 与实际对比 + 偏差决策(drift)
        -> 入样本库(sample_store)
        -> [按策略] 训练/重训/开新工况(trainer / phase_rules)
        -> 记录日志(predictions.jsonl / events.jsonl)

The pure-Python `process_tick` is what `run_simulation.py` calls in a loop, and
what the Claude subagents invoke (one tick at a time) via `deg_loop.cli`.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from . import (config, dataio, drift, features, model_selector, phase_rules,
               predictor, sample_store, sim_clock)

# Retrain a phase at least every N newly-added samples even without drift.
RETRAIN_EVERY = 10
MIN_TRAINABLE = config.MODEL_TIERS["baseline_max"]  # 8


def _log(path, record: dict) -> None:
    config.ensure_runtime_dirs()
    record = {"ts": datetime.now().isoformat(timespec="seconds"), **record}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _should_retrain(phase: str, count: int, drift_action: str | None) -> tuple[bool, str]:
    if drift_action == "retrain_phase":
        return True, "drift 触发重训"
    if not predictor.has_model(phase):
        if count >= MIN_TRAINABLE:
            return True, f"首次达到可训练样本量 {count}"
        return False, f"样本 {count} < {MIN_TRAINABLE}, 暂用基线"
    # tier upgrade?
    meta = predictor.load_meta(phase)
    cur_family = meta.get("model_family")
    want_family = model_selector.select_family(count)["family"]
    if want_family != cur_family:
        return True, f"样本量达到新档位 {cur_family}->{want_family}, 升级模型"
    if count % RETRAIN_EVERY == 0:
        return True, f"每 {RETRAIN_EVERY} 条定期重训 (count={count})"
    return False, "无需重训"


def process_tick(_process_cache: pd.DataFrame | None = None) -> dict | None:
    """Advance the simulation by one sample and run the full loop. Returns a
    summary dict, or None if the simulation is exhausted."""
    tick = sim_clock.next_tick(advance=True)
    if tick is None:
        return None

    process = _process_cache if _process_cache is not None else dataio.load_process()
    sample_time = pd.Timestamp(tick.sample_time)
    win = sim_clock.process_window(sample_time, process)
    feat = features.build_feature_row(sample_time, win)

    event = {
        "index": tick.index,
        "sample_id": tick.sample_id,
        "sample_time": tick.sample_time,
        "actual_DEG_pct": tick.actual_DEG_pct,
    }

    if not feat.get("_usable"):
        event["status"] = "skipped_no_process"
        _log(config.EVENT_LOG, event)
        return event

    # 1) identify operating condition
    ident = phase_rules.identify(feat)
    phase = ident["phase"]
    event["phase"] = phase
    event["phase_confidence"] = ident["confidence"]
    event["is_novel"] = ident["is_novel"]
    event["phase_reason"] = ident["reason"]

    if phase is None:
        event["status"] = "skipped_no_phase"
        _log(config.EVENT_LOG, event)
        return event

    # 2) predict (if a model already exists) BEFORE we add this sample
    prediction = None
    drift_result = None
    if predictor.has_model(phase):
        pred = predictor.predict(phase, feat)
        prediction = pred["prediction"]
        drift_result = drift.assess(phase, prediction, tick.actual_DEG_pct, ident)
        _log(config.PREDICTION_LOG, {
            "sample_id": tick.sample_id,
            "sample_time": tick.sample_time,
            "phase": phase,
            "prediction": prediction,
            "actual": tick.actual_DEG_pct,
            "residual": tick.actual_DEG_pct - prediction,
            "pred_std": pred["pred_std"],
            "model_type": pred["model_type"],
            "classification": drift_result["classification"],
            "action": drift_result["action"],
        })
        event["prediction"] = prediction
        event["residual"] = tick.actual_DEG_pct - prediction
        event["drift"] = drift_result

    # 3) novelty -> open a new 工况 and route the sample there
    routed_phase = phase
    if ident["is_novel"]:
        feed = ident["signature"].get("feed_flow")
        if feed is not None:
            new_name = f"regime_{int(round(feed / 1000))}k"
            phase_rules.register_phase(
                new_name, center=feed, std=1500.0,
                lo=feed - 4000, hi=feed + 4000,
                note=f"运行中自动发现 (feed~{feed:.0f})")
            routed_phase = new_name
            event["opened_phase"] = new_name

    # 4) add sample to its phase library
    count = sample_store.append_sample(
        routed_phase, tick.sample_id, tick.sample_time,
        tick.actual_DEG_pct, feat)
    event["routed_phase"] = routed_phase
    event["phase_sample_count"] = count

    # refresh phase envelope from real data once enough samples exist
    df_phase = sample_store.load_phase(routed_phase)
    feeds = df_phase.get("now_feed_flow")
    if feeds is not None:
        phase_rules.refit_envelopes(routed_phase, feeds.tolist())

    # 5) decide whether to (re)train
    drift_action = drift_result["action"] if drift_result else None
    do_train, why = _should_retrain(routed_phase, count, drift_action)
    event["retrain"] = {"triggered": do_train, "reason": why}
    if do_train:
        res = trainer_train(routed_phase)
        event["train_result"] = res

    event["status"] = "ok"
    _log(config.EVENT_LOG, event)
    return event


def trainer_train(phase: str) -> dict:
    # imported lazily so a missing xgboost doesn't break import of this module
    from . import trainer
    return trainer.train_phase(phase)
