"""Central configuration for the DEG_Agent.

All paths are computed relative to this file so the package works regardless of
the caller's working directory.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------
AGENT_ROOT: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = AGENT_ROOT.parent
PREDICTION_ROOT: Path = PROJECT_ROOT / "DEG_Prediction"

# Where train_phase_model() drops one folder per phase (containing model.json
# and metadata.json). The agent treats this directory as the model registry.
MODELS_DIR: Path = PREDICTION_ROOT / "outputs" / "deg_xgboost_analysis"

# Wide_Model_Data is used by examples / fallback feature lookup, never required
# at production inference time.
DATASET_FILE: Path = PREDICTION_ROOT / "outputs" / "deg_nn_dataset" / "DEG_NN_Dataset.xlsx"

# ---------------------------------------------------------------------------
# LLM configuration (loaded from .env so secrets stay out of git)
# ---------------------------------------------------------------------------
load_dotenv(AGENT_ROOT / ".env")

OPENAI_API_KEY: str | None = os.environ.get("OPENAI_API_KEY")
OPENAI_BASE_URL: str = os.environ.get("OPENAI_BASE_URL", "https://api.zchat.tech/v1")
LLM_MODEL: str = os.environ.get("LLM_MODEL", "gemini-3-pro")


def assert_ready() -> None:
    """Best-effort preflight check for missing files / config."""
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and fill in your key."
        )
    if not MODELS_DIR.exists():
        raise FileNotFoundError(
            f"Model registry directory not found: {MODELS_DIR}\n"
            "Train the per-phase models first by running:\n"
            "  cd ../DEG_Prediction && python scripts/run_deg_xgboost_analysis.py"
        )
