import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from churn import config  # noqa: E402
from churn.data import load_customers  # noqa: E402


@pytest.fixture(scope="session")
def customers_df():
    return load_customers()


@pytest.fixture()
def temp_db(tmp_path, monkeypatch):
    """Point the app at a throw-away SQLite file so tests never touch real data."""
    path = tmp_path / "test.db"
    monkeypatch.setattr(config, "DB_PATH", path)
    return path


@pytest.fixture()
def risky_customer():
    return {
        "Age_Group": "18-24", "Region": "East", "Customer_Segment": "Growth", "Tenure_Months": 4,
        "Monthly_Spend_INR": 8000, "Transactions_90D": 3, "Support_Tickets_90D": 6, "Avg_Response_Hours": 28,
        "Satisfaction_Score": 1, "App_Logins_30D": 2, "Days_Since_Last_Purchase": 95,
        "Discount_Usage_Pct": 10, "Payment_Failures_90D": 4,
    }


@pytest.fixture()
def safe_customer():
    return {
        "Age_Group": "45-54", "Region": "Central", "Customer_Segment": "Premium", "Tenure_Months": 30,
        "Monthly_Spend_INR": 5000, "Transactions_90D": 10, "Support_Tickets_90D": 1, "Avg_Response_Hours": 6,
        "Satisfaction_Score": 4, "App_Logins_30D": 25, "Days_Since_Last_Purchase": 10,
        "Discount_Usage_Pct": 45, "Payment_Failures_90D": 0,
    }
