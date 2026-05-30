"""Operating-condition (工况) identification.

Strategy
--------
A new sample is routed to a phase by matching its steady-state process
signature (primarily the feed flow, plus its short-term volatility) against a
set of learnable phase *envelopes* stored in runtime/phase_definitions.json.

- If the signature lands inside a known envelope -> that phase.
- If it is near a known envelope -> that phase, with lower confidence.
- If it is far from every known envelope -> flagged as `novel` so the
  deviation handler can decide whether to open a brand-new phase
  (e.g. startup / shutdown_prep), exactly like the 5.3 "新工况" branch.

The envelopes are bootstrapped from coarse feed-flow thresholds and then
*tightened* from the collected samples as the sample library grows
(`refit_envelopes`).
"""

from __future__ import annotations

import json
from typing import Optional

import numpy as np

from . import config

# Variables used as the phase signature. feed_flow dominates; the others help
# disambiguate transients and shutdowns.
SIGNATURE_VARS = ["feed_flow", "ester1_temp", "final_pressure"]

# Minimum feed_flow spread (kg/h) an envelope is allowed to have. Without a
# floor, a phase whose early samples happen to cluster tightly would collapse
# its envelope and start mislabelling normal variation as "new conditions".
MIN_FEED_STD = 1500.0
ENVELOPE_HALF_WIDTH_STD = 4.0      # range = center ± this * std

# Bootstrap envelopes (used until enough real samples exist to refit).
# Derived from the historical ZCP14 data analysis:
#   stable        feed ~ 50000
#   reduced_rate  feed ~ 44000
#   low_rate      feed ~ 39000 (historical low-load segment)
DEFAULT_DEFINITIONS = {
    "stable": {
        "feed_flow": {"center": 50000.0, "std": 1500.0, "min": 47000.0, "max": 56000.0},
        "n_samples": 0,
        "source": "bootstrap",
        "note": "正常稳产, 进料流量高且平稳",
    },
    "reduced_rate": {
        "feed_flow": {"center": 44000.0, "std": 1500.0, "min": 41000.0, "max": 47000.0},
        "n_samples": 0,
        "source": "bootstrap",
        "note": "减产工况, 进料流量中等",
    },
    "low_rate": {
        "feed_flow": {"center": 39000.0, "std": 1500.0, "min": 30000.0, "max": 41000.0},
        "n_samples": 0,
        "source": "bootstrap",
        "note": "低负荷工况, 进料流量明显偏低",
    },
}


def load_definitions() -> dict:
    if config.PHASE_DEFS_FILE.exists():
        return json.loads(config.PHASE_DEFS_FILE.read_text(encoding="utf-8"))
    save_definitions(DEFAULT_DEFINITIONS)
    return dict(DEFAULT_DEFINITIONS)


def save_definitions(defs: dict) -> None:
    config.ensure_runtime_dirs()
    config.PHASE_DEFS_FILE.write_text(
        json.dumps(defs, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _signature(feature_row: dict) -> dict:
    """Extract the steady-state signature from a wide feature row."""
    sig = {}
    for var in SIGNATURE_VARS:
        # prefer 1h-window mean (steadier); fall back to the instantaneous value
        val = feature_row.get(f"win_1h_{var}_mean")
        if val is None:
            val = feature_row.get(f"now_{var}")
        sig[var] = val
    sig["feed_flow_std_1h"] = feature_row.get("win_1h_feed_flow_std")
    return sig


def identify(feature_row: dict, defs: Optional[dict] = None) -> dict:
    """Route a feature row to a phase.

    Returns dict: {phase, confidence, is_novel, reason, signature, scores}.
    """
    defs = defs if defs is not None else load_definitions()
    sig = _signature(feature_row)
    feed = sig.get("feed_flow")

    if feed is None:
        return {
            "phase": None,
            "confidence": 0.0,
            "is_novel": False,
            "reason": "进料流量缺失, 无法识别工况",
            "signature": sig,
            "scores": {},
        }

    # z-distance of feed_flow to each phase centroid
    scores = {}
    for name, d in defs.items():
        ff = d.get("feed_flow", {})
        center = ff.get("center")
        std = max(float(ff.get("std", 1.0)), 1.0)
        if center is None:
            continue
        z = abs(feed - center) / std
        in_range = ff.get("min", -np.inf) <= feed <= ff.get("max", np.inf)
        scores[name] = {"z": round(z, 3), "in_range": bool(in_range)}

    # 1) exact range match wins
    in_range = [n for n, s in scores.items() if s["in_range"]]
    if len(in_range) == 1:
        name = in_range[0]
        z = scores[name]["z"]
        return _result(name, sig, scores, z,
                       reason=f"feed_flow={feed:.0f} 落在 {name} 区间内")
    if len(in_range) > 1:
        # overlapping ranges: pick the closest centroid
        name = min(in_range, key=lambda n: scores[n]["z"])
        return _result(name, sig, scores, scores[name]["z"],
                       reason=f"feed_flow={feed:.0f} 同时匹配 {in_range}, 取最近 {name}")

    # 2) no range match -> nearest centroid, but check novelty
    if not scores:
        return {
            "phase": None, "confidence": 0.0, "is_novel": True,
            "reason": "无任何已知工况定义", "signature": sig, "scores": scores,
        }
    name = min(scores, key=lambda n: scores[n]["z"])
    z = scores[name]["z"]
    if z > config.DRIFT["envelope_z"]:
        return {
            "phase": name,             # best guess, but flagged novel
            "confidence": round(float(np.exp(-z)), 3),
            "is_novel": True,
            "reason": (f"feed_flow={feed:.0f} 距所有已知工况都很远 "
                       f"(最近 {name} z={z:.1f} > {config.DRIFT['envelope_z']}), 疑似新工况"),
            "signature": sig,
            "scores": scores,
        }
    return _result(name, sig, scores, z,
                   reason=f"feed_flow={feed:.0f} 最接近 {name} (z={z:.2f})")


def _result(name, sig, scores, z, reason) -> dict:
    return {
        "phase": name,
        "confidence": round(float(np.exp(-z)), 3),
        "is_novel": False,
        "reason": reason,
        "signature": sig,
        "scores": scores,
    }


def register_phase(name: str, center: float, std: float, lo: float, hi: float,
                   note: str = "") -> dict:
    """Create / overwrite a phase definition (used when opening a new 工况)."""
    defs = load_definitions()
    defs[name] = {
        "feed_flow": {"center": float(center), "std": float(std),
                      "min": float(lo), "max": float(hi)},
        "n_samples": 0,
        "source": "registered",
        "note": note,
    }
    save_definitions(defs)
    return defs[name]


def refit_envelopes(phase: str, feed_values) -> Optional[dict]:
    """Refresh a phase envelope from its collected feed_flow values.

    The std is floored (MIN_FEED_STD) and the range is built as center ±
    ENVELOPE_HALF_WIDTH_STD*std so a tightly-clustered phase never collapses
    into a needle that rejects normal variation as novelty.
    """
    feed_values = [float(v) for v in feed_values if v is not None and np.isfinite(v)]
    if len(feed_values) < 10:
        return None
    arr = np.asarray(feed_values)
    center = float(np.median(arr))
    std = max(float(np.std(arr, ddof=0)), MIN_FEED_STD)
    defs = load_definitions()
    d = defs.get(phase, {})
    boot = d.get("feed_flow", {})
    # never let the envelope become narrower than the bootstrap range
    lo = min(center - ENVELOPE_HALF_WIDTH_STD * std, boot.get("min", np.inf))
    hi = max(center + ENVELOPE_HALF_WIDTH_STD * std, boot.get("max", -np.inf))
    d["feed_flow"] = {"center": center, "std": std, "min": float(lo), "max": float(hi)}
    d["n_samples"] = len(feed_values)
    d["source"] = "refit"
    defs[phase] = d
    save_definitions(defs)
    return d
