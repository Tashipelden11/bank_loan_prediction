"""Model loading and prediction logic."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from app.utils import (
    MODEL_PATH,
    get_approval_status,
    get_risk_level,
    get_trust_score,
)

ROOT = Path(__file__).resolve().parent.parent


def load_model_artifact() -> dict | None:
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def predict_default(features: pd.DataFrame) -> dict:
    """Run prediction and return structured results."""
    artifact = load_model_artifact()
    if artifact is None:
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run: python train_model.py"
        )

    model = artifact["model"]
    feature_names = artifact["feature_names"]
    X = features[feature_names]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        default_probability = float(proba[1])
    else:
        pred = int(model.predict(X)[0])
        default_probability = float(pred)

    prediction_label = 1 if default_probability >= 0.5 else 0
    trustworthy = prediction_label == 0

    return {
        "default_probability": default_probability,
        "default_probability_pct": round(default_probability * 100, 1),
        "trust_score": get_trust_score(default_probability),
        "risk_level": get_risk_level(default_probability),
        "approval_status": get_approval_status(default_probability),
        "trustworthy": trustworthy,
        "prediction_label": prediction_label,
        "best_model_name": artifact.get("best_model_name", "Unknown"),
    }
