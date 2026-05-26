"""Input preprocessing for loan default prediction."""

from __future__ import annotations

import pandas as pd

from app.utils import CONTRACT_OPTIONS, WALL_MATERIAL_OPTIONS

WALL_COLUMNS = list(WALL_MATERIAL_OPTIONS.values())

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


def wall_material_to_one_hot(wall_label: str) -> dict[str, int]:
    """Convert wall material selection to one-hot encoded columns."""
    column = WALL_MATERIAL_OPTIONS[wall_label]
    return {col: (1 if col == column else 0) for col in WALL_COLUMNS}


def preprocess_user_input(form_data: dict) -> pd.DataFrame:
    """
    Transform Streamlit form values into model-ready feature DataFrame.

    form_data keys:
        contract_type, owns_car, owns_house, num_children, income,
        loan_amount, monthly_payment, goods_price, wall_material,
        bureau_loan_count, avg_credit_sum, avg_debt
    """
    contract_encoded = 0 if CONTRACT_OPTIONS[form_data["contract_type"]] == "Cash loans" else 1
    owns_car = 1 if form_data["owns_car"] == "Yes" else 0
    owns_house = 1 if form_data["owns_house"] == "Yes" else 0
    wall_one_hot = wall_material_to_one_hot(form_data["wall_material"])

    row = {
        "NAME_CONTRACT_TYPE": contract_encoded,
        "owns_car": owns_car,
        "owns_house": owns_house,
        "num_children": int(form_data["num_children"]),
        "income": float(form_data["income"]),
        "loan_amount": float(form_data["loan_amount"]),
        "monthly_payment": float(form_data["monthly_payment"]),
        "goods_price": float(form_data["goods_price"]),
        "bureau_loan_count": int(form_data["bureau_loan_count"]),
        "avg_credit_sum": float(form_data["avg_credit_sum"]),
        "avg_debt": float(form_data["avg_debt"]),
        **wall_one_hot,
    }

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)
