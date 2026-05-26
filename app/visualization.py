"""Plotly charts for the loan prediction dashboard."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.express as px


def feature_importance_chart(importance: dict) -> go.Figure:
    sorted_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:12]
    features = [item[0].replace("WALLSMATERIAL_MODE_", "") for item in sorted_items]
    values = [item[1] for item in sorted_items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color="#2563eb",
            text=[f"{v:.3f}" for v in values],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Feature Importance",
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
        template="plotly_white",
    )
    return fig


def model_comparison_chart(metrics: list[dict]) -> go.Figure:
    models = [m["model"] for m in metrics]
    fig = go.Figure()
    for metric, color in [
        ("accuracy", "#16a34a"),
        ("precision", "#2563eb"),
        ("recall", "#ca8a04"),
        ("f1_score", "#dc2626"),
    ]:
        fig.add_trace(
            go.Bar(
                name=metric.replace("_", " ").title(),
                x=models,
                y=[m[metric] for m in metrics],
                marker_color=color,
            )
        )
    fig.update_layout(
        barmode="group",
        title="Model Performance Comparison",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1]),
        height=420,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def risk_gauge_chart(default_probability_pct: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=default_probability_pct,
            number={"suffix": "%"},
            title={"text": "Default Risk"},
            delta={"reference": 30},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1e40af"},
                "steps": [
                    {"range": [0, 30], "color": "#bbf7d0"},
                    {"range": [30, 60], "color": "#fef08a"},
                    {"range": [60, 100], "color": "#fecaca"},
                ],
                "threshold": {
                    "line": {"color": "#dc2626", "width": 4},
                    "thickness": 0.8,
                    "value": 60,
                },
            },
        )
    )
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def probability_meter(trust_score: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=trust_score,
            number={"suffix": "%"},
            title={"text": "Trust Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#059669"},
                "steps": [
                    {"range": [0, 40], "color": "#fecaca"},
                    {"range": [40, 70], "color": "#fef08a"},
                    {"range": [70, 100], "color": "#bbf7d0"},
                ],
            },
        )
    )
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def financial_summary_cards_data(
    income: float,
    loan_amount: float,
    avg_debt: float,
    monthly_payment: float,
) -> list[dict]:
    debt_to_income = (avg_debt / max(income, 1)) * 100
    loan_to_income = (loan_amount / max(income, 1)) * 100
    payment_ratio = (monthly_payment / max(income / 12, 1)) * 100

    return [
        {"label": "Annual Income", "value": income, "format": "currency"},
        {"label": "Loan Amount", "value": loan_amount, "format": "currency"},
        {"label": "Debt-to-Income", "value": debt_to_income, "format": "percent"},
        {"label": "Payment Burden", "value": payment_ratio, "format": "percent"},
        {"label": "Loan-to-Income", "value": loan_to_income, "format": "percent"},
    ]


def default_distribution_chart(df) -> go.Figure:
    if df is None or df.empty:
        return go.Figure()
    fig = px.histogram(
        df,
        x="default",
        color="default",
        labels={"default": "Default (1=Yes)"},
        title="Default Distribution in Dataset",
        color_discrete_map={0: "#16a34a", 1: "#dc2626"},
    )
    fig.update_layout(showlegend=False, height=350, template="plotly_white")
    return fig
