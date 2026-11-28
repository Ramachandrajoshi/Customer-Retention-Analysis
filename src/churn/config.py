"""Central configuration.

Every setting can be overridden with an environment variable so the same code
runs on a laptop, in Docker, or on a cloud platform without code changes
(12-factor style configuration).
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = Path(os.getenv("CHURN_DATA_PATH", PROJECT_ROOT / "data" / "raw" / "customers.xlsx"))
MODEL_PATH = Path(os.getenv("CHURN_MODEL_PATH", PROJECT_ROOT / "models" / "churn_model.joblib"))
METRICS_PATH = Path(os.getenv("CHURN_METRICS_PATH", PROJECT_ROOT / "reports" / "model_metrics.json"))
DB_PATH = Path(os.getenv("CHURN_DB_PATH", PROJECT_ROOT / "data" / "churn_platform.db"))
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Risk-score cut-offs for the Low / Medium / High bands shown to business users.
# (The model's yes/no "will churn" decision threshold is stored in the model bundle.)
MEDIUM_RISK_THRESHOLD = float(os.getenv("CHURN_MEDIUM_THRESHOLD", "0.40"))
HIGH_RISK_THRESHOLD = float(os.getenv("CHURN_HIGH_THRESHOLD", "0.60"))

RANDOM_STATE = 42
TEST_SIZE = 0.20
