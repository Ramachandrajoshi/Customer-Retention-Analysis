"""REST API exposing the churn model as a service.

Run:  uvicorn api.main:app --reload --port 8000
Docs: http://localhost:8000/docs
"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn import db  # noqa: E402
from churn.data import FEATURES, load_customers  # noqa: E402
from churn.service import ValidationError, get_service  # noqa: E402


@asynccontextmanager
async def lifespan(_app):
    """Load the model and make sure the database is ready before serving requests."""
    db.seed_customers(load_customers())
    get_service()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Customer Churn Risk API",
    version="1.0.0",
    description="Churn-risk scoring and retention recommendations. Decision support only.",
)


class CustomerIn(BaseModel):
    Age_Group: Literal["18-24", "25-34", "35-44", "45-54", "55+"]
    Region: Literal["Central", "East", "North", "South", "West"]
    Customer_Segment: Literal["Growth", "Premium", "Value"]
    Tenure_Months: int = Field(ge=0, le=120)
    Monthly_Spend_INR: float = Field(ge=0, le=50000)
    Transactions_90D: int = Field(ge=0, le=200)
    Support_Tickets_90D: int = Field(ge=0, le=50)
    Avg_Response_Hours: float = Field(ge=0, le=168)
    Satisfaction_Score: int = Field(ge=1, le=5)
    App_Logins_30D: int = Field(ge=0, le=300)
    Days_Since_Last_Purchase: int = Field(ge=0, le=365)
    Discount_Usage_Pct: float = Field(ge=0, le=100)
    Payment_Failures_90D: int = Field(ge=0, le=30)

    model_config = {
        "json_schema_extra": {
            "example": {
                "Age_Group": "25-34", "Region": "East", "Customer_Segment": "Growth", "Tenure_Months": 6,
                "Monthly_Spend_INR": 3200, "Transactions_90D": 4, "Support_Tickets_90D": 5,
                "Avg_Response_Hours": 26, "Satisfaction_Score": 2, "App_Logins_30D": 3,
                "Days_Since_Last_Purchase": 75, "Discount_Usage_Pct": 20, "Payment_Failures_90D": 3,
            }
        }
    }


@app.get("/health")
def health():
    """Liveness/readiness probe for container platforms."""
    svc = get_service()
    return {"status": "ok", "model_version": svc.model_version}


@app.get("/model")
def model_info():
    svc = get_service()
    return {"model_name": svc.model_name, "model_version": svc.model_version, "test_metrics": svc.test_metrics}


@app.post("/predict")
def predict(customer: CustomerIn):
    record = customer.model_dump()
    try:
        result = get_service().predict(record)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors)
    result["prediction_id"] = db.save_prediction(result, record, source="api")
    return result


@app.get("/customers/{customer_id}/risk")
def customer_risk(customer_id: str):
    customer = db.get_customer(customer_id)
    if customer is None:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
    result = get_service().predict(customer)
    result["customer_id"] = customer_id
    result["prediction_id"] = db.save_prediction(
        result, {f: customer[f] for f in FEATURES}, source="api", customer_id=customer_id
    )
    return result
