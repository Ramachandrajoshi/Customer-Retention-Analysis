"""Loading, schema definition and validation of customer data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config

ID_COLUMN = "Customer_ID"
TARGET = "Churned"

CATEGORICAL_FEATURES = ["Age_Group", "Region", "Customer_Segment"]
NUMERIC_FEATURES = [
    "Tenure_Months",
    "Monthly_Spend_INR",
    "Transactions_90D",
    "Support_Tickets_90D",
    "Avg_Response_Hours",
    "Satisfaction_Score",
    "App_Logins_30D",
    "Days_Since_Last_Purchase",
    "Discount_Usage_Pct",
    "Payment_Failures_90D",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
ALL_COLUMNS = [ID_COLUMN] + FEATURES + [TARGET]

CATEGORY_VALUES = {
    "Age_Group": ["18-24", "25-34", "35-44", "45-54", "55+"],
    "Region": ["Central", "East", "North", "South", "West"],
    "Customer_Segment": ["Growth", "Premium", "Value"],
}

# Valid ranges, taken from the data dictionary and the observed data.
NUMERIC_RANGES = {
    "Tenure_Months": (0, 120),
    "Monthly_Spend_INR": (0, 50000),
    "Transactions_90D": (0, 200),
    "Support_Tickets_90D": (0, 50),
    "Avg_Response_Hours": (0, 168),
    "Satisfaction_Score": (1, 5),
    "App_Logins_30D": (0, 300),
    "Days_Since_Last_Purchase": (0, 365),
    "Discount_Usage_Pct": (0, 100),
    "Payment_Failures_90D": (0, 30),
}

FRIENDLY_NAMES = {
    "Age_Group": "Age group",
    "Region": "Region",
    "Customer_Segment": "Customer segment",
    "Tenure_Months": "Tenure (months)",
    "Monthly_Spend_INR": "Monthly spend (INR)",
    "Transactions_90D": "Transactions (90 days)",
    "Support_Tickets_90D": "Support tickets (90 days)",
    "Avg_Response_Hours": "Avg support response (hours)",
    "Satisfaction_Score": "Satisfaction score (1-5)",
    "App_Logins_30D": "App logins (30 days)",
    "Days_Since_Last_Purchase": "Days since last purchase",
    "Discount_Usage_Pct": "Discount usage (%)",
    "Payment_Failures_90D": "Payment failures (90 days)",
}


def load_customers(path: Path | str | None = None) -> pd.DataFrame:
    """Read the customer workbook and return a clean DataFrame with a 0/1 target."""
    path = Path(path or config.DATA_PATH)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)
    missing = set(ALL_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df[ALL_COLUMNS].copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if df[TARGET].isna().any():
        raise ValueError("Target column 'Churned' must contain only Yes/No values")
    df[TARGET] = df[TARGET].astype(int)
    return df


def validate_customer(record: dict) -> list[str]:
    """Return a list of human-readable problems with one customer record (empty = valid)."""
    errors: list[str] = []
    for col in CATEGORICAL_FEATURES:
        value = record.get(col)
        if value not in CATEGORY_VALUES[col]:
            errors.append(f"{col} must be one of {CATEGORY_VALUES[col]} (got {value!r})")
    for col in NUMERIC_FEATURES:
        value = record.get(col)
        low, high = NUMERIC_RANGES[col]
        if value is None or isinstance(value, bool):
            errors.append(f"{col} is required")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{col} must be a number (got {value!r})")
            continue
        if not low <= number <= high:
            errors.append(f"{col} must be between {low} and {high} (got {value})")
    return errors


def data_quality_report(df: pd.DataFrame) -> dict:
    """Summarise data quality: size, missing values, duplicates, out-of-range values, class balance."""
    out_of_range = {}
    for col, (low, high) in NUMERIC_RANGES.items():
        bad = int(((df[col] < low) | (df[col] > high)).sum())
        if bad:
            out_of_range[col] = bad
    unknown_categories = {}
    for col, allowed in CATEGORY_VALUES.items():
        bad = int((~df[col].isin(allowed)).sum())
        if bad:
            unknown_categories[col] = bad
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items() if v},
        "duplicate_customer_ids": int(df[ID_COLUMN].duplicated().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "out_of_range_values": out_of_range,
        "unknown_categories": unknown_categories,
        "churned_count": int(df[TARGET].sum()),
        "churn_rate_pct": round(float(df[TARGET].mean() * 100), 2),
    }
