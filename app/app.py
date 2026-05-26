"""
AI-Powered Bank Loan Default Prediction System
Streamlit application for loan approval risk assessment.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from app.bootstrap import ensure_model_artifacts
from app.prediction import load_model_artifact, predict_default
from app.preprocessing import preprocess_user_input
from app.utils import (
    IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    build_recommendation,
    financial_stability_summary,
    format_currency,
    load_json,
)
from app.visualization import (
    feature_importance_chart,
    model_comparison_chart,
    probability_meter,
    risk_gauge_chart,
)

st.set_page_config(
    page_title="Bank Loan AI Assistant",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing AI model (first run may take a minute)...")
def init_system() -> bool:
    """Load or train model artifacts once per server process."""
    return ensure_model_artifacts()

CUSTOM_CSS = """
<style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1e3a5f; }
    .sub-header { color: #64748b; margin-bottom: 1.5rem; }
    .result-approved { background: #dcfce7; padding: 1rem; border-radius: 8px; border-left: 5px solid #16a34a; }
    .result-conditional { background: #fef9c3; padding: 1rem; border-radius: 8px; border-left: 5px solid #ca8a04; }
    .result-rejected { background: #fee2e2; padding: 1rem; border-radius: 8px; border-left: 5px solid #dc2626; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar() -> str:
    st.sidebar.title("🏦 Loan AI Platform")
    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigation",
        ["Loan Application", "Model Insights", "About"],
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")
    st.sidebar.info(
        "This system uses machine learning to assess loan default risk "
        "using only banking and financial features from the training dataset."
    )
    if load_model_artifact():
        artifact = load_model_artifact()
        st.sidebar.success(f"Model loaded: {artifact.get('best_model_name', 'Active')}")
    else:
        st.sidebar.error("Model not found. Run `python train_model.py` first.")
    return page


def render_loan_form() -> dict | None:
    st.markdown('<p class="main-header">Loan Default Risk Assessment</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Enter customer financial details for AI-powered loan approval analysis.</p>',
        unsafe_allow_html=True,
    )

    with st.form("loan_application_form", clear_on_submit=False):
        col1, col2 = st.columns(2)

        with col1:
            contract_type = st.selectbox(
                "Contract Type",
                ["Cash Loan", "Revolving Loan"],
            )
            owns_car = st.selectbox("Owns Car", ["Yes", "No"])
            owns_house = st.selectbox("Owns House", ["Yes", "No"])
            num_children = st.number_input(
                "Number of Children", min_value=0, max_value=10, value=0, step=1
            )
            income = st.number_input(
                "Income ($)", min_value=0.0, value=50000.0, step=1000.0, format="%.2f"
            )
            loan_amount = st.number_input(
                "Loan Amount ($)", min_value=0.0, value=25000.0, step=500.0, format="%.2f"
            )
            monthly_payment = st.number_input(
                "Monthly Payment ($)",
                min_value=0.0,
                value=800.0,
                step=50.0,
                format="%.2f",
            )

        with col2:
            goods_price = st.number_input(
                "Goods Price ($)", min_value=0.0, value=25000.0, step=500.0, format="%.2f"
            )
            bureau_loan_count = st.number_input(
                "Bureau Loan Count (previous loans)",
                min_value=0,
                max_value=30,
                value=2,
                step=1,
            )
            avg_credit_sum = st.number_input(
                "Average Credit Sum ($)",
                min_value=0.0,
                value=15000.0,
                step=500.0,
                format="%.2f",
            )
            avg_debt = st.number_input(
                "Average Debt ($)",
                min_value=0.0,
                value=10000.0,
                step=500.0,
                format="%.2f",
            )
            wall_material = st.selectbox(
                "Wall Material Type",
                ["Block", "Mixed", "Monolithic", "Others", "Panel", "Stone/Brick", "Wooden"],
            )

        submitted = st.form_submit_button("Analyze Loan Application", type="primary", use_container_width=True)

    if submitted:
        return {
            "contract_type": contract_type,
            "owns_car": owns_car,
            "owns_house": owns_house,
            "num_children": num_children,
            "income": income,
            "loan_amount": loan_amount,
            "monthly_payment": monthly_payment,
            "goods_price": goods_price,
            "wall_material": wall_material,
            "bureau_loan_count": bureau_loan_count,
            "avg_credit_sum": avg_credit_sum,
            "avg_debt": avg_debt,
        }
    return None


def render_results(form_data: dict, result: dict) -> None:
    status = result["approval_status"]
    status_class = {
        "APPROVED": "result-approved",
        "CONDITIONAL": "result-conditional",
        "REJECTED": "result-rejected",
    }.get(status, "result-conditional")

    st.markdown("---")
    st.subheader("Assessment Results")

    if status == "APPROVED":
        st.success(f"Loan Approval Status: **{status}**")
    elif status == "CONDITIONAL":
        st.warning(f"Loan Approval Status: **{status}**")
    else:
        st.error(f"Loan Approval Status: **{status}**")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Trust Score", f"{result['trust_score']}%")
    m2.metric("Default Probability", f"{result['default_probability_pct']}%")
    m3.metric("Risk Level", result["risk_level"])
    m4.metric(
        "Trustworthy",
        "Yes" if result["trustworthy"] else "No",
    )

    st.progress(min(result["trust_score"] / 100, 1.0))

    fin_summary = financial_stability_summary(
        income=form_data["income"],
        loan_amount=form_data["loan_amount"],
        avg_debt=form_data["avg_debt"],
        monthly_payment=form_data["monthly_payment"],
        bureau_loan_count=int(form_data["bureau_loan_count"]),
        owns_house=form_data["owns_house"] == "Yes",
        owns_car=form_data["owns_car"] == "Yes",
    )
    recommendation = build_recommendation(
        default_probability=result["default_probability"],
        income=form_data["income"],
        avg_debt=form_data["avg_debt"],
        monthly_payment=form_data["monthly_payment"],
        bureau_loan_count=int(form_data["bureau_loan_count"]),
    )

    st.markdown(f'<div class="{status_class}">', unsafe_allow_html=True)
    st.markdown("**Financial Analysis**")
    st.write(fin_summary)
    st.markdown("**Recommendation**")
    st.write(recommendation)
    st.markdown("</div>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.plotly_chart(
            risk_gauge_chart(result["default_probability_pct"]),
            use_container_width=True,
        )
    with chart_col2:
        st.plotly_chart(
            probability_meter(result["trust_score"]),
            use_container_width=True,
        )

    card_cols = st.columns(5)
    cards = [
        ("Income", format_currency(form_data["income"])),
        ("Loan Amount", format_currency(form_data["loan_amount"])),
        ("Avg Debt", format_currency(form_data["avg_debt"])),
        ("Monthly Payment", format_currency(form_data["monthly_payment"])),
        ("Bureau Loans", str(int(form_data["bureau_loan_count"]))),
    ]
    for col, (label, value) in zip(card_cols, cards):
        col.metric(label, value)


def render_model_insights() -> None:
    st.markdown('<p class="main-header">Model Insights</p>', unsafe_allow_html=True)
    metrics_data = load_json(METRICS_PATH)
    importance_data = load_json(IMPORTANCE_PATH)

    if not metrics_data:
        st.warning("Model metrics not found. Run `python train_model.py` to train models.")
        return

    comparison = metrics_data.get("comparison", [])
    best = metrics_data.get("best_model", "N/A")
    st.info(f"Best performing model (by F1-score): **{best}**")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(model_comparison_chart(comparison), use_container_width=True)
    with col2:
        if importance_data:
            st.plotly_chart(
                feature_importance_chart(importance_data),
                use_container_width=True,
            )
        else:
            st.write("Feature importance data unavailable.")

    st.subheader("Model Metrics Table")
    st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)


def render_about() -> None:
    st.markdown('<p class="main-header">About This System</p>', unsafe_allow_html=True)
    st.markdown(
        """
        **AI-Powered Bank Loan Default Prediction System** simulates a real banking
        loan approval platform. Customers provide only financial and contract-related
        information available in the training dataset—no personal identifiers.

        ### How it works
        1. User submits loan application details via the form.
        2. Input is preprocessed to match training features.
        3. The trained ML model predicts default probability.
        4. Trust score, risk level, and approval recommendation are displayed.

        ### Risk levels
        - **0–30%** default probability → Low Risk
        - **31–60%** → Medium Risk
        - **Above 60%** → High Risk

        ### Tech stack
        Python · Streamlit · Scikit-learn · Pandas · Plotly · Joblib
        """
    )


def main() -> None:
    if not init_system():
        st.error(
            "Could not load or train the ML model. "
            "From the project root run: `python train_model.py`"
        )
        return

    page = render_sidebar()

    if page == "Loan Application":

        form_data = render_loan_form()
        if form_data:
            with st.spinner("Analyzing application with AI model..."):
                features = preprocess_user_input(form_data)
                result = predict_default(features)
            render_results(form_data, result)

    elif page == "Model Insights":
        render_model_insights()
    else:
        render_about()


if __name__ == "__main__":
    main()
