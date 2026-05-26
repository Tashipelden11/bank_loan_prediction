"""Ensure ML artifacts exist (local, Render, Streamlit Cloud)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.pkl"
METRICS_PATH = ROOT / "models" / "model_metrics.json"
DATA_PATH = ROOT / "data" / "loan_data.csv"


def artifacts_ready() -> bool:
    return MODEL_PATH.exists() and METRICS_PATH.exists()


def ensure_model_artifacts() -> bool:
    """
    Train models when artifacts are missing (e.g. fresh clone, *.pkl gitignored).
    Safe to call on every deploy; no-op when files already exist.
    """
    if artifacts_ready():
        return True

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    from train_model import train_models

    train_models()
    return artifacts_ready()
