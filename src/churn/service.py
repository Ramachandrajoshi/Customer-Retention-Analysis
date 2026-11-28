"""Prediction service: the single entry point the UI and API use.

UI / API  ->  ChurnService  ->  model artefact + recommendation rules + database
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .data import FEATURES, FRIENDLY_NAMES, NUMERIC_FEATURES, validate_customer
from .recommend import recommend_actions


class ValidationError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def risk_band(probability: float, medium: float | None = None, high: float | None = None) -> str:
    medium = config.MEDIUM_RISK_THRESHOLD if medium is None else medium
    high = config.HIGH_RISK_THRESHOLD if high is None else high
    if probability >= high:
        return "High"
    if probability >= medium:
        return "Medium"
    return "Low"


class ChurnService:
    def __init__(self, model_path: Path | str | None = None):
        path = Path(model_path or config.MODEL_PATH)
        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}. Run: python analysis/train_model.py")
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.model_name = bundle["model_name"]
        self.model_version = bundle["model_version"]
        self.decision_threshold = bundle["decision_threshold"]
        self.reference = bundle["reference_customer"]
        self.test_metrics = bundle["test_metrics"]

    # -- helpers ----------------------------------------------------------------
    @staticmethod
    def _clean(customer: dict) -> dict:
        record = {f: customer.get(f) for f in FEATURES}
        for f in NUMERIC_FEATURES:
            if record[f] is not None and not isinstance(record[f], bool):
                try:
                    record[f] = float(record[f])
                except (TypeError, ValueError):
                    pass
        return record

    def _proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(frame[FEATURES])[:, 1]

    def explain(self, record: dict, probability: float, top_n: int = 5) -> list[dict]:
        """What-if explanation: how much would the score change if this one field were 'typical'?

        Positive impact = this field pushes risk UP compared with a typical customer.
        Works for any model type.
        """
        rows = []
        for f in FEATURES:
            if record[f] == self.reference[f]:
                continue
            what_if = dict(record)
            what_if[f] = self.reference[f]
            rows.append((f, what_if))
        if not rows:
            return []
        frame = pd.DataFrame([r for _, r in rows])
        deltas = probability - self._proba(frame)
        drivers = [
            {
                "feature": f,
                "label": FRIENDLY_NAMES[f],
                "value": record[f],
                "typical_value": self.reference[f],
                "impact": round(float(d), 4),
            }
            for (f, _), d in zip(rows, deltas)
        ]
        drivers.sort(key=lambda d: abs(d["impact"]), reverse=True)
        return drivers[:top_n]

    # -- public API -------------------------------------------------------------
    def predict(self, customer: dict) -> dict:
        record = self._clean(customer)
        errors = validate_customer(record)
        if errors:
            raise ValidationError(errors)
        probability = float(self._proba(pd.DataFrame([record]))[0])
        band = risk_band(probability)
        return {
            "churn_probability": round(probability, 4),
            "risk_band": band,
            "predicted_churn": probability >= self.decision_threshold,
            "drivers": self.explain(record, probability),
            "actions": recommend_actions(record, band),
            "model_name": self.model_name,
            "model_version": self.model_version,
        }

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score many customers at once (used for the at-risk list)."""
        out = df.copy()
        out["Churn_Risk_Score"] = self._proba(out).round(4)
        out["Risk_Band"] = [risk_band(p) for p in out["Churn_Risk_Score"]]
        return out


@lru_cache(maxsize=1)
def get_service() -> ChurnService:
    """Load the model once per process."""
    return ChurnService()
