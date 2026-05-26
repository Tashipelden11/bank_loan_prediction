"""Shared utilities for the loan prediction application."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.pkl"
METRICS_PATH = ROOT / "models" / "model_metrics.json"
IMPORTANCE_PATH = ROOT / "models" / "feature_importance.json"

WALL_MATERIAL_OPTIONS = {
    "Block": "WALLSMATERIAL_MODE_Block",
    "Mixed": "WALLSMATERIAL_MODE_Mixed",
    "Monolithic": "WALLSMATERIAL_MODE_Monolithic",
    "Others": "WALLSMATERIAL_MODE_Others",
    "Panel": "WALLSMATERIAL_MODE_Panel",
    "Stone/Brick": "WALLSMATERIAL_MODE_Stone, brick",
    "Wooden": "WALLSMATERIAL_MODE_Wooden",
}

CONTRACT_OPTIONS = {
    "Cash Loan": "Cash loans",
    "Revolving Loan": "Revolving loans",
}


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def get_risk_level(default_probability: float) -> str:
    pct = default_probability * 100
    if pct <= 30:
        return "Low Risk"
    if pct <= 60:
        return "Medium Risk"
    return "High Risk"


def get_approval_status(default_probability: float) -> str:
    if default_probability <= 0.35:
        return "APPROVED"
    if default_probability <= 0.55:
        return "CONDITIONAL"
    return "REJECTED"


def get_trust_score(default_probability: float) -> float:
    return round((1 - default_probability) * 100, 1)


def build_recommendation(
    default_probability: float,
    income: float,
    avg_debt: float,
    monthly_payment: float,
    bureau_loan_count: int,
) -> str:
    risk = get_risk_level(default_probability)
    debt_ratio = avg_debt / max(income, 1)
    payment_burden = monthly_payment / max(income / 12, 1)

    if risk == "Low Risk":
        return (
            "Customer has stable income and manageable debt. "
            "Default probability is low. Loan approval is recommended."
        )
    if risk == "Medium Risk":
        if debt_ratio > 0.4:
            return (
                "Moderate default risk detected. Debt-to-income is elevated. "
                "Consider lower loan amount or shorter tenure before approval."
            )
        return (
            "Customer shows acceptable financial profile with some risk factors. "
            "Conditional approval with enhanced monitoring is recommended."
        )
    if payment_burden > 0.35:
        return (
            "High default risk. Monthly payment burden is significant relative to income. "
            "Loan approval is not recommended at current terms."
        )
    if bureau_loan_count > 5:
        return (
            "High default risk with extensive prior loan history. "
            "Recommend rejection or require additional collateral."
        )
    return (
        "High default probability identified. "
        "Customer does not meet trust thresholds for standard loan approval."
    )


def financial_stability_summary(
    income: float,
    loan_amount: float,
    avg_debt: float,
    monthly_payment: float,
    bureau_loan_count: int,
    owns_house: bool,
    owns_car: bool,
) -> str:
    debt_ratio = avg_debt / max(income, 1)
    loan_ratio = loan_amount / max(income, 1)
    lines = []

    if income >= 50000:
        lines.append("Income level appears stable and supports repayment capacity.")
    else:
        lines.append("Income is modest; repayment capacity should be monitored closely.")

    if debt_ratio < 0.25:
        lines.append("Debt exposure is relatively low compared to income.")
    elif debt_ratio < 0.45:
        lines.append("Debt levels are moderate and within typical banking tolerance.")
    else:
        lines.append("Debt levels are elevated relative to income.")

    if loan_ratio < 0.5:
        lines.append("Requested loan amount is reasonable relative to annual income.")
    else:
        lines.append("Loan amount is high relative to income, increasing repayment pressure.")

    if bureau_loan_count <= 2:
        lines.append("Limited prior bureau loan history suggests lower credit utilization.")
    elif bureau_loan_count <= 5:
        lines.append("Moderate credit history with manageable prior loan exposure.")
    else:
        lines.append("Extensive prior loan history may indicate higher credit risk.")

    assets = []
    if owns_house:
        assets.append("home ownership")
    if owns_car:
        assets.append("vehicle ownership")
    if assets:
        lines.append(f"Positive indicators: {', '.join(assets)}.")

    if monthly_payment / max(income / 12, 1) < 0.25:
        lines.append("Monthly payment burden appears manageable.")
    else:
        lines.append("Monthly payment represents a significant share of monthly income.")

    return " ".join(lines)
