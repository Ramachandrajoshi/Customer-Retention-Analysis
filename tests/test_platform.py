"""Functional test cases TC-01 .. TC-10 (see docs/test_cases.md for the expected vs actual table)."""
import numpy as np
import pandas as pd
import pytest

from churn import analytics, db
from churn.data import FEATURES, ID_COLUMN, TARGET, data_quality_report, validate_customer
from churn.features import add_business_flags
from churn.model import evaluate, split
from churn.recommend import recommend_actions
from churn.service import ChurnService, ValidationError, risk_band


@pytest.fixture(scope="module")
def svc():
    return ChurnService()


# TC-01 -------------------------------------------------------------------------
def test_tc01_dataset_loads_with_expected_schema(customers_df):
    assert customers_df.shape == (2200, 15)
    assert set(customers_df[TARGET].unique()) == {0, 1}


# TC-02 -------------------------------------------------------------------------
def test_tc02_data_quality_checks_pass(customers_df):
    report = data_quality_report(customers_df)
    assert report["missing_values"] == {}
    assert report["duplicate_customer_ids"] == 0
    assert report["out_of_range_values"] == {}
    assert report["unknown_categories"] == {}


# TC-03 -------------------------------------------------------------------------
def test_tc03_churn_rate_kpi_is_correct(customers_df):
    small = pd.DataFrame({TARGET: [1, 0, 0, 1, 0, 0, 0, 1, 0, 0], "Monthly_Spend_INR": [100] * 10,
                          "Satisfaction_Score": [3] * 10, "Tenure_Months": [12] * 10})
    assert analytics.churn_rate(small) == 30.0
    kpis = analytics.core_kpis(customers_df)
    assert kpis["churned_customers"] == 643
    assert kpis["churn_rate_pct"] == pytest.approx(643 / 2200 * 100, abs=0.01)


# TC-04 -------------------------------------------------------------------------
def test_tc04_no_target_leakage_and_flags_correct(svc, customers_df):
    used = set(svc.pipeline.named_steps["prep"].get_feature_names_out())
    assert ID_COLUMN not in used and TARGET not in used
    X_train, X_test, _, _ = split(customers_df)
    assert set(X_train.index).isdisjoint(X_test.index)
    flags = add_business_flags(pd.DataFrame([{**{f: 0 for f in FEATURES}, "Satisfaction_Score": 2,
                                              "Payment_Failures_90D": 1, "Tenure_Months": 12}]))
    assert flags.loc[0, "Low_Satisfaction"] == 1
    assert flags.loc[0, "Repeat_Payment_Failures"] == 0
    assert flags.loc[0, "New_Customer_12M"] == 1


# TC-05 -------------------------------------------------------------------------
def test_tc05_model_returns_valid_probability(svc, risky_customer, safe_customer):
    risky = svc.predict(risky_customer)
    safe = svc.predict(safe_customer)
    for result in (risky, safe):
        assert 0.0 <= result["churn_probability"] <= 1.0
        assert result["risk_band"] in {"Low", "Medium", "High"}
    assert risky["churn_probability"] > safe["churn_probability"]
    assert svc.predict(risky_customer)["churn_probability"] == risky["churn_probability"]  # deterministic


# TC-06 -------------------------------------------------------------------------
def test_tc06_invalid_input_is_rejected(svc, safe_customer):
    bad = {**safe_customer, "Satisfaction_Score": 7, "Region": "Mars"}
    errors = validate_customer(bad)
    assert any("Satisfaction_Score" in e for e in errors)
    assert any("Region" in e for e in errors)
    with pytest.raises(ValidationError):
        svc.predict(bad)
    with pytest.raises(ValidationError):
        svc.predict({**safe_customer, "Tenure_Months": "abc"})


# TC-07 -------------------------------------------------------------------------
def test_tc07_risk_band_boundaries():
    assert risk_band(0.39, 0.40, 0.60) == "Low"
    assert risk_band(0.40, 0.40, 0.60) == "Medium"
    assert risk_band(0.599, 0.40, 0.60) == "Medium"
    assert risk_band(0.60, 0.40, 0.60) == "High"


# TC-08 -------------------------------------------------------------------------
def test_tc08_recommendations_follow_rules(risky_customer, safe_customer):
    risky_rules = {a["rule"] for a in recommend_actions(risky_customer, "High")}
    assert {"R0", "R1", "R2", "R3", "R4", "R5", "R6"} <= risky_rules
    safe_actions = recommend_actions(safe_customer, "Low")
    assert [a["rule"] for a in safe_actions] == ["BAND"]
    assert recommend_actions(risky_customer, "High")[0]["priority"] == 1


# TC-09 -------------------------------------------------------------------------
def test_tc09_prediction_saved_and_retrieved(temp_db, svc, customers_df, safe_customer):
    assert db.seed_customers(customers_df) == 2200
    assert db.seed_customers(customers_df) == 2200  # seeding twice does not duplicate
    assert db.get_customer("C00003")["Region"] == "Central"
    result = svc.predict(safe_customer)
    pid = db.save_prediction(result, safe_customer, source="test")
    history = db.recent_predictions()
    assert history.iloc[0]["id"] == pid
    assert history.iloc[0]["risk_band"] == result["risk_band"]


# TC-10 -------------------------------------------------------------------------
def test_tc10_api_endpoints(temp_db, risky_customer):
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        ok = client.post("/predict", json=risky_customer)
        assert ok.status_code == 200
        assert {"churn_probability", "risk_band", "actions", "prediction_id"} <= ok.json().keys()
        assert client.post("/predict", json={**risky_customer, "Satisfaction_Score": 9}).status_code == 422
        assert client.get("/customers/C00003/risk").status_code == 200
        assert client.get("/customers/NOPE/risk").status_code == 404


# Model quality gate (supports Activity 7) ------------------------------------------
def test_model_beats_random_and_bands_are_ordered(svc, customers_df):
    _, X_test, _, y_test = split(customers_df)
    proba = svc.pipeline.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, proba, svc.decision_threshold)
    assert metrics["roc_auc"] > 0.55
    bands = np.array([risk_band(p) for p in proba])
    assert y_test[bands == "High"].mean() > y_test[bands == "Low"].mean()
