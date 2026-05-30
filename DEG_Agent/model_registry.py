"""Discover and load the per-phase DEG models trained by DEG_Prediction.

The registry treats `outputs/deg_xgboost_analysis/<phase>/metadata.json` as the
contract; nothing in this module needs to be changed when a new phase is added,
as long as it follows the same layout.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("xgboost is required to load XGBoost phase models") from exc


@dataclass
class PhaseModel:
    """A single phase model, ready to predict."""

    phase: str
    metadata: dict
    model_dir: Path
    predict_fn: Callable[[dict], float]

    @property
    def feature_names(self) -> list[str]:
        return list(self.metadata["features"]["names"])

    @property
    def model_type(self) -> str:
        return str(self.metadata["model"]["type"])

    @property
    def test_metrics(self) -> dict:
        return dict(self.metadata.get("metrics", {}).get("test", {}))

    def predict(self, feature_row: dict) -> float:
        return float(self.predict_fn(feature_row))


def _xgb_predictor(model_path: Path, feature_names: list[str]) -> Callable[[dict], float]:
    booster = xgb.Booster()
    booster.load_model(str(model_path))

    def predict(feature_row: dict) -> float:
        x = np.array(
            [[_to_float(feature_row.get(c)) for c in feature_names]],
            dtype=float,
        )
        dm = xgb.DMatrix(x, feature_names=feature_names, missing=np.nan)
        return float(booster.predict(dm)[0])

    return predict


def _ridge_predictor(model_path: Path, feature_names: list[str]) -> Callable[[dict], float]:
    spec = json.loads(model_path.read_text(encoding="utf-8"))
    median = pd.Series(spec["median"])
    mean = pd.Series(spec["mean"])
    std = pd.Series(spec["std"])
    beta = np.array(spec["beta"], dtype=float)

    def predict(feature_row: dict) -> float:
        x = pd.Series({c: _to_float(feature_row.get(c)) for c in feature_names})
        x = x.reindex(feature_names).fillna(median.reindex(feature_names))
        x = (x - mean.reindex(feature_names)) / std.reindex(feature_names).replace(0, 1.0)
        return float(beta[0] + np.dot(beta[1:], x.values))

    return predict


def _to_float(value) -> float:
    if value is None:
        return float("nan")
    try:
        f = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return f


def discover_models(models_dir: Path) -> dict[str, PhaseModel]:
    """Scan `models_dir` and return a {phase_name: PhaseModel} mapping."""
    registry: dict[str, PhaseModel] = {}
    if not models_dir.exists():
        return registry

    for entry in sorted(models_dir.iterdir()):
        if not entry.is_dir():
            continue
        meta_path = entry / "metadata.json"
        if not meta_path.exists():
            continue
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        phase = metadata["phase"]
        model_file = entry / metadata["model"]["file"]
        feature_names = list(metadata["features"]["names"])

        kind = metadata["model"]["type"]
        if kind == "xgboost":
            predict_fn = _xgb_predictor(model_file, feature_names)
        elif kind == "ridge":
            predict_fn = _ridge_predictor(model_file, feature_names)
        else:
            raise ValueError(f"Unsupported model.type='{kind}' for phase '{phase}'")

        registry[phase] = PhaseModel(
            phase=phase,
            metadata=metadata,
            model_dir=entry,
            predict_fn=predict_fn,
        )
    return registry


def summarize_registry(registry: dict[str, PhaseModel]) -> str:
    """Render a compact human/LLM-readable description of available phases."""
    lines = ["Available phase models:"]
    for phase, pm in registry.items():
        data = pm.metadata.get("data", {})
        period = data.get("training_period", ["?", "?"])
        test = pm.test_metrics
        lines.append(
            f"  - phase='{phase}'  model={pm.model_type}  "
            f"training={period[0]}~{period[1]}  "
            f"n_train={data.get('n_train', '?')}  "
            f"test_mape%={test.get('mape_pct', float('nan')):.2f}  "
            f"target_train_mean={data.get('target_train_mean', float('nan')):.3f}"
        )
    return "\n".join(lines)
