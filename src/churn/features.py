"""Business-rule feature engineering.

EDA showed that churn rises in steps rather than in a straight line
(e.g. satisfaction 1-2 churns far more than 3-5; customers with 0-5 app
logins churn more than everyone else). These yes/no flags let a linear
model capture those steps and are easy to explain to business users.

The cut-offs are conventional business definitions, not tuned values:
  Low satisfaction       score <= 2 on a 1-5 scale
  Repeat payment failure >= 2 failures in 90 days
  High support load      >= 4 tickets in 90 days (dataset mean is 3.5)
  Lapsed purchaser       > 60 days since last purchase
  Low app engagement     <= 5 logins in 30 days
  New customer           tenure <= 12 months (first year)
"""
from __future__ import annotations

import pandas as pd

FLAG_RULES = {
    "Low_Satisfaction": ("Satisfaction_Score", "<=", 2),
    "Repeat_Payment_Failures": ("Payment_Failures_90D", ">=", 2),
    "High_Support_Tickets": ("Support_Tickets_90D", ">=", 4),
    "Lapsed_Purchaser_60D": ("Days_Since_Last_Purchase", ">", 60),
    "Low_App_Engagement": ("App_Logins_30D", "<=", 5),
    "New_Customer_12M": ("Tenure_Months", "<=", 12),
}
FLAG_FEATURES = list(FLAG_RULES)

_OPS = {
    "<=": lambda s, v: s <= v,
    ">=": lambda s, v: s >= v,
    ">": lambda s, v: s > v,
}


def add_business_flags(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of X with one 0/1 column per business rule."""
    X = X.copy()
    for flag, (column, op, value) in FLAG_RULES.items():
        X[flag] = _OPS[op](X[column], value).astype(int)
    return X


def flag_feature_names(transformer, input_features):
    """Column names produced by add_business_flags (lets sklearn report feature names)."""
    return list(input_features) + FLAG_FEATURES
