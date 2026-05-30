"""Deviation / drift decision engine (image1 §5.3).

When a prediction is compared against the actual lab DEG, classify the
situation and recommend an action:

    normal       residual within band                  -> log only
    outlier      one large residual, phase still fits   -> flag, keep watching
    model_drift  rolling error >> historical CV error,
                 phase classification consistent        -> retrain THIS phase
    novel        large residual AND process signature
                 outside every known envelope           -> open a new 工况

This module is deterministic; the Claude `deviation-handler` subagent reads its
output and narrates / executes the recommended action.
"""

from __future__ import annotations

import json

import numpy as np

from . import config, predictor


def recent_residuals(phase: str, window: int) -> list[float]:
    """Last `window` absolute residuals logged for a phase."""
    if not config.PREDICTION_LOG.exists():
        return []
    res = []
    for line in config.PREDICTION_LOG.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("phase") == phase and rec.get("residual") is not None:
            res.append(abs(float(rec["residual"])))
    return res[-window:]


def assess(phase: str, prediction: float, actual: float,
           identify_result: dict, *,
           recent_override: list[float] | None = None,
           hist_rmse_override: float | None = None) -> dict:
    """Classify a single (prediction, actual) outcome for a phase.

    `recent_override` / `hist_rmse_override` let callers (tests / the deviation
    demo) inject a rolling-residual history and a historical error instead of
    reading them from the on-disk logs.
    """
    residual = float(actual - prediction)
    abs_res = abs(residual)
    warn = config.DRIFT["abs_residual_warn"]
    window = config.DRIFT["rolling_window"]

    # historical reference error for the phase (CV RMSE from metadata)
    hist_rmse = hist_rmse_override
    if hist_rmse is None and predictor.has_model(phase):
        hist_rmse = predictor.load_meta(phase).get("metrics", {}).get(
            "cross_val", {}).get("rmse")

    # include the current residual in the rolling stats
    if recent_override is not None:
        recent = [abs(r) for r in recent_override][-(window - 1):] + [abs_res]
    else:
        recent = recent_residuals(phase, window - 1) + [abs_res]
    rolling_mae = float(np.mean(recent)) if recent else abs_res
    # median is robust to a single spike, so it separates a sustained drift
    # from a one-off outlier.
    rolling_median = float(np.median(recent)) if recent else abs_res
    consecutive_large = 0
    for r in reversed(recent):
        if r > warn:
            consecutive_large += 1
        else:
            break

    factor = config.DRIFT["mape_drift_factor"]
    need_consec = config.DRIFT["consecutive_for_drift"]
    is_novel = bool(identify_result.get("is_novel"))

    # drift signals (computed independently of the single-point warn band)
    sustained = bool(hist_rmse and len(recent) >= 3
                     and rolling_median > hist_rmse * factor)
    consecutive_drift = consecutive_large >= need_consec

    # ---- decision tree (most severe first) ----
    if is_novel and abs_res > warn:
        cls, action = "novel", "open_new_phase"
        reason = (f"残差 {residual:+.4f} 偏大且工艺签名离群 "
                  f"({identify_result.get('reason')}), 疑似新工况")
    elif consecutive_drift:
        cls, action = "model_drift", "retrain_phase"
        reason = f"连续 {consecutive_large} 条残差超过 ±{warn:.3f}, 判定模型漂移"
    elif sustained:
        cls, action = "model_drift", "retrain_phase"
        reason = (f"近 {len(recent)} 条滚动中位残差={rolling_median:.4f} 超过历史 CV RMSE "
                  f"{hist_rmse:.4f} 的 {factor}×, 持续偏离, 判定模型漂移")
    elif abs_res > warn:
        cls, action = "outlier", "flag_watch"
        reason = (f"单条残差 {residual:+.4f} 偏大, 但工况匹配且非持续, "
                  f"先标记观察(疑似单点化验异常)")
    else:
        cls, action = "normal", "log_only"
        reason = f"残差 {residual:+.4f} 在告警阈值 ±{warn:.3f} 内"

    return {
        "phase": phase,
        "residual": residual,
        "abs_residual": abs_res,
        "rolling_mae": rolling_mae,
        "rolling_median": rolling_median,
        "n_recent": len(recent),
        "consecutive_large": consecutive_large,
        "hist_cv_rmse": hist_rmse,
        "is_novel": is_novel,
        "classification": cls,
        "action": action,
        "reason": reason,
    }
