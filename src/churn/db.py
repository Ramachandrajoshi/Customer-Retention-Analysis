"""SQLite persistence for customers and prediction history.

Only anonymised IDs and behavioural attributes are stored (no names, phone
numbers or emails), supporting NFR-02. Swapping SQLite for PostgreSQL in the
cloud would only require changing this module.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config
from .data import ALL_COLUMNS, ID_COLUMN

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    Customer_ID TEXT PRIMARY KEY,
    Age_Group TEXT NOT NULL,
    Region TEXT NOT NULL,
    Customer_Segment TEXT NOT NULL,
    Tenure_Months INTEGER NOT NULL,
    Monthly_Spend_INR REAL NOT NULL,
    Transactions_90D INTEGER NOT NULL,
    Support_Tickets_90D INTEGER NOT NULL,
    Avg_Response_Hours REAL NOT NULL,
    Satisfaction_Score INTEGER NOT NULL,
    App_Logins_30D INTEGER NOT NULL,
    Days_Since_Last_Purchase INTEGER NOT NULL,
    Discount_Usage_Pct REAL NOT NULL,
    Payment_Failures_90D INTEGER NOT NULL,
    Churned INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    customer_id TEXT,
    source TEXT NOT NULL,
    churn_probability REAL NOT NULL,
    risk_band TEXT NOT NULL,
    predicted_churn INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    input_json TEXT NOT NULL,
    actions_json TEXT NOT NULL
);
"""


@contextmanager
def connect(db_path: Path | str | None = None):
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path=None) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def seed_customers(df: pd.DataFrame, db_path=None) -> int:
    """Load the customer dataset into the database if it is empty. Returns rows in the table."""
    init_db(db_path)
    with connect(db_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        if count == 0:
            placeholders = ",".join("?" * len(ALL_COLUMNS))
            rows = df[ALL_COLUMNS].astype(object).values.tolist()
            conn.executemany(f"INSERT INTO customers ({','.join(ALL_COLUMNS)}) VALUES ({placeholders})", rows)
            count = len(rows)
    return count


def load_customer_table(db_path=None) -> pd.DataFrame:
    with connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM customers ORDER BY Customer_ID", conn)


def get_customer(customer_id: str, db_path=None) -> dict | None:
    with connect(db_path) as conn:
        row = conn.execute(f"SELECT * FROM customers WHERE {ID_COLUMN} = ?", (customer_id,)).fetchone()
    return dict(row) if row else None


def save_prediction(result: dict, customer: dict, source: str, customer_id: str | None = None, db_path=None) -> int:
    init_db(db_path)
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO predictions
               (created_at, customer_id, source, churn_probability, risk_band, predicted_churn,
                model_version, input_json, actions_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                customer_id,
                source,
                result["churn_probability"],
                result["risk_band"],
                int(result["predicted_churn"]),
                result["model_version"],
                json.dumps(customer, default=str),
                json.dumps(result["actions"]),
            ),
        )
        return int(cur.lastrowid)


def recent_predictions(limit: int = 50, db_path=None) -> pd.DataFrame:
    init_db(db_path)
    with connect(db_path) as conn:
        return pd.read_sql_query(
            """SELECT id, created_at, customer_id, source, churn_probability, risk_band,
                      predicted_churn, model_version
               FROM predictions ORDER BY id DESC LIMIT ?""",
            conn,
            params=(limit,),
        )
