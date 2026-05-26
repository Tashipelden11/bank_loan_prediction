"""
Train and evaluate loan default prediction models.
Generates synthetic data if loan_data.csv is missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "loan_data.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
METRICS_PATH = ROOT / "models" / "model_metrics.json"
IMPORTANCE_PATH = ROOT / "models" / "feature_importance.json"
PREPROCESSOR_PATH = ROOT / "models" / "preprocessor.pkl"

WALL_COLUMNS = [
    "WALLSMATERIAL_MODE_Block",
    "WALLSMATERIAL_MODE_Mixed",
    "WALLSMATERIAL_MODE_Monolithic",
    "WALLSMATERIAL_MODE_Others",
    "WALLSMATERIAL_MODE_Panel",
    "WALLSMATERIAL_MODE_Stone, brick",
    "WALLSMATERIAL_MODE_Wooden",
]

FEATURE_COLUMNS = [
    "NAME_CONTRACT_TYPE",
    "owns_car",
    "owns_house",
    "num_children",
    "income",
    "loan_amount",
    "monthly_payment",
    "goods_price",
    *WALL_COLUMNS,
    "bureau_loan_count",
    "avg_credit_sum",
    "avg_debt",
]


def generate_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Create realistic synthetic loan data aligned with project features."""
    rng = np.random.default_rng(seed)

    contract_types = rng.choice(
        ["Cash loans", "Revolving loans"], n_samples, p=[0.72, 0.28]
    )
    owns_car = rng.choice([0, 1], n_samples, p=[0.55, 0.45])
    owns_house = rng.choice([0, 1], n_samples, p=[0.48, 0.52])
    num_children = rng.poisson(0.8, n_samples).clip(0, 5)
    income = rng.lognormal(mean=10.6, sigma=0.45, size=n_samples).clip(15000, 500000)
    loan_amount = (income * rng.uniform(0.15, 1.2, n_samples)).clip(5000, 400000)
    goods_price = loan_amount * rng.uniform(0.85, 1.15, n_samples)
    monthly_payment = (loan_amount / rng.integers(12, 84, n_samples)).clip(500, 25000)
    bureau_loan_count = rng.poisson(2.2, n_samples).clip(0, 15)
    avg_credit_sum = (loan_amount * rng.uniform(0.3, 1.5, n_samples)).clip(1000, 600000)
    avg_debt = (income * rng.uniform(0.05, 0.65, n_samples)).clip(0, 200000)

    wall_labels = [
        "Block",
        "Mixed",
        "Monolithic",
        "Others",
        "Panel",
        "Stone, brick",
        "Wooden",
    ]
    wall_probs = [0.18, 0.12, 0.22, 0.08, 0.15, 0.17, 0.08]
    wall_choice = rng.choice(wall_labels, n_samples, p=wall_probs)

    wall_matrix = np.zeros((n_samples, len(WALL_COLUMNS)), dtype=int)
    wall_map = {
        "Block": "WALLSMATERIAL_MODE_Block",
        "Mixed": "WALLSMATERIAL_MODE_Mixed",
        "Monolithic": "WALLSMATERIAL_MODE_Monolithic",
        "Others": "WALLSMATERIAL_MODE_Others",
        "Panel": "WALLSMATERIAL_MODE_Panel",
        "Stone, brick": "WALLSMATERIAL_MODE_Stone, brick",
        "Wooden": "WALLSMATERIAL_MODE_Wooden",
    }
    for i, label in enumerate(wall_choice):
        col = wall_map[label]
        wall_matrix[i, WALL_COLUMNS.index(col)] = 1

    debt_ratio = avg_debt / np.maximum(income, 1)
    payment_ratio = monthly_payment / np.maximum(income / 12, 1)
    loan_to_income = loan_amount / np.maximum(income, 1)

    default_score = (
        0.35 * debt_ratio
        + 0.25 * payment_ratio
        + 0.20 * loan_to_income
        + 0.10 * (bureau_loan_count / 10)
        - 0.08 * owns_house
        - 0.06 * owns_car
        + 0.05 * num_children
        + rng.normal(0, 0.08, n_samples)
    )
    default_prob = 1 / (1 + np.exp(-(default_score - 0.55) * 4))
    default = (rng.random(n_samples) < default_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in range(n_samples)],
            "default": default,
            "NAME_CONTRACT_TYPE": contract_types,
            "owns_car": owns_car,
            "owns_house": owns_house,
            "num_children": num_children,
            "income": np.round(income, 2),
            "loan_amount": np.round(loan_amount, 2),
            "monthly_payment": np.round(monthly_payment, 2),
            "goods_price": np.round(goods_price, 2),
            "bureau_loan_count": bureau_loan_count,
            "avg_credit_sum": np.round(avg_credit_sum, 2),
            "avg_debt": np.round(avg_debt, 2),
        }
    )
    for j, col in enumerate(WALL_COLUMNS):
        df[col] = wall_matrix[:, j]

    return df


def load_and_prepare_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load CSV, handle missing values, return features and target."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Generating dataset at {DATA_PATH}...")
        generate_dataset().to_csv(DATA_PATH, index=False)

    df = pd.read_csv(DATA_PATH)

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df = df.dropna(subset=FEATURE_COLUMNS + ["default"])
    numeric_cols = [
        "num_children",
        "income",
        "loan_amount",
        "monthly_payment",
        "goods_price",
        "bureau_loan_count",
        "avg_credit_sum",
        "avg_debt",
        *WALL_COLUMNS,
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["owns_car"] = df["owns_car"].fillna(0).astype(int)
    df["owns_house"] = df["owns_house"].fillna(0).astype(int)
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    X = df[FEATURE_COLUMNS].copy()
    y = df["default"].astype(int)

    # Encode categoricals for sklearn
    X["NAME_CONTRACT_TYPE"] = X["NAME_CONTRACT_TYPE"].map(
        {"Cash loans": 0, "Revolving loans": 1, "Cash Loan": 0, "Revolving Loan": 1}
    ).fillna(0)
    X["owns_car"] = X["owns_car"].astype(int)
    X["owns_house"] = X["owns_house"].astype(int)

    return X, y, FEATURE_COLUMNS


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    }


def train_models() -> None:
    X, y, feature_names = load_and_prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    trained = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(name, model, X_test, y_test)
        results.append(metrics)
        trained[name] = model
        print(
            f"{name}: accuracy={metrics['accuracy']:.4f}, "
            f"f1={metrics['f1_score']:.4f}"
        )

    best = max(results, key=lambda m: m["f1_score"])
    best_name = best["model"]
    best_model = trained[best_name]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": best_model,
        "feature_names": feature_names,
        "best_model_name": best_name,
    }
    joblib.dump(artifact, MODEL_PATH)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({"comparison": results, "best_model": best_name}, f, indent=2)

    importance = {}
    estimator = best_model
    if hasattr(best_model, "named_steps"):
        estimator = best_model.named_steps.get("clf", best_model)
    if hasattr(estimator, "feature_importances_"):
        importance = dict(zip(feature_names, estimator.feature_importances_.tolist()))
    elif hasattr(estimator, "coef_"):
        importance = dict(zip(feature_names, np.abs(estimator.coef_[0]).tolist()))
    else:
        importance = {name: 0.0 for name in feature_names}

    with open(IMPORTANCE_PATH, "w", encoding="utf-8") as f:
        json.dump(importance, f, indent=2)

    print(f"\nBest model: {best_name} (F1={best['f1_score']:.4f})")
    print(f"Saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_models()
    sys.exit(0)
