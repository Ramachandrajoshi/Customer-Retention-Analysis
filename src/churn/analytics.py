"""Business KPIs and segment analysis shared by the EDA script and the dashboard."""
from __future__ import annotations

import pandas as pd

from .data import TARGET


def churn_rate(df: pd.DataFrame) -> float:
    """Churn rate (%) = churned customers / total customers x 100."""
    if len(df) == 0:
        return 0.0
    return round(float(df[TARGET].sum()) / len(df) * 100, 2)


def core_kpis(df: pd.DataFrame) -> dict:
    """Headline KPIs for the dashboard."""
    churned = df[df[TARGET] == 1]
    return {
        "total_customers": int(len(df)),
        "churned_customers": int(len(churned)),
        "churn_rate_pct": churn_rate(df),
        "avg_monthly_spend_inr": round(float(df["Monthly_Spend_INR"].mean()), 2) if len(df) else 0.0,
        "avg_satisfaction": round(float(df["Satisfaction_Score"].mean()), 2) if len(df) else 0.0,
        "avg_tenure_months": round(float(df["Tenure_Months"].mean()), 1) if len(df) else 0.0,
        # Monthly revenue already lost through churned customers.
        "monthly_revenue_lost_inr": round(float(churned["Monthly_Spend_INR"].sum()), 2),
    }


def churn_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers, churned customers and churn rate per value of a column."""
    grouped = (
        df.groupby(column, observed=True)[TARGET]
        .agg(customers="count", churned="sum")
        .reset_index()
    )
    grouped["churn_rate_pct"] = (grouped["churned"] / grouped["customers"] * 100).round(2)
    return grouped


def churn_by_band(df: pd.DataFrame, column: str, bins: list, labels: list[str]) -> pd.DataFrame:
    """Churn rate for a numeric column cut into labelled bands."""
    banded = df.assign(**{f"{column}_band": pd.cut(df[column], bins=bins, labels=labels, include_lowest=True)})
    return churn_by(banded, f"{column}_band")


def churned_vs_retained_means(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Average of each numeric column for churned vs retained customers."""
    means = df.groupby(TARGET)[columns].mean().T
    means.columns = ["Retained (avg)", "Churned (avg)"]
    means["Difference"] = means["Churned (avg)"] - means["Retained (avg)"]
    return means.round(2)
