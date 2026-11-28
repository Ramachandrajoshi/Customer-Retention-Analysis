"""Feature preparation, model training and evaluation (Workbook Activities 5-7)."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config
from .data import CATEGORICAL_FEATURES, CATEGORY_VALUES, FEATURES, NUMERIC_FEATURES, TARGET
from .features import FLAG_FEATURES, add_business_flags, flag_feature_names


def build_preprocessor(with_flags: bool = True) -> ColumnTransformer:
    """One-hot encode categories, standardise numbers, pass 0/1 flags through.

    Lives inside the Pipeline, so it is fitted on training rows only
    (no information from the test set leaks into training).
    Customer_ID is not listed, so it is dropped automatically.
    """
    transformers = [
        (
            "cat",
            OneHotEncoder(
                categories=[CATEGORY_VALUES[c] for c in CATEGORICAL_FEATURES],
                handle_unknown="ignore",
                drop="first",
            ),
            CATEGORICAL_FEATURES,
        ),
        ("num", StandardScaler(), NUMERIC_FEATURES),
    ]
    if with_flags:
        transformers.append(("flag", "passthrough", FLAG_FEATURES))
    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def make_pipeline(clf, with_flags: bool = True) -> Pipeline:
    steps = []
    if with_flags:
        steps.append(("flags", FunctionTransformer(add_business_flags, feature_names_out=flag_feature_names)))
    steps += [("prep", build_preprocessor(with_flags)), ("clf", clf)]
    return Pipeline(steps)


def candidate_models() -> dict[str, Pipeline]:
    """Models compared during development. class_weight='balanced' offsets the 29/71 class imbalance."""
    return {
        "Logistic Regression (raw features only)": make_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=2000), with_flags=False
        ),
        "Logistic Regression": make_pipeline(LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Random Forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=400,
                max_depth=6,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
                n_jobs=-1,
            )
        ),
        "Gradient Boosting": make_pipeline(
            GradientBoostingClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=config.RANDOM_STATE)
        ),
    }


def split(df: pd.DataFrame):
    """Stratified 80/20 split so both sets keep the same churn rate."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)


def evaluate(y_true, proba, threshold: float) -> dict:
    """Classification metrics at a given probability threshold."""
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def cross_validate_models(X_train, y_train) -> dict:
    """5-fold stratified CV on the training set only, used to choose the model."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    results = {}
    for name, pipe in candidate_models().items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["roc_auc", "recall", "precision", "f1"])
        results[name] = {
            metric: round(float(scores[f"test_{metric}"].mean()), 4) for metric in ["roc_auc", "recall", "precision", "f1"]
        }
    return results


def feature_importance(pipe: Pipeline) -> pd.DataFrame:
    """Global importance: |coefficient| for linear models, impurity importance for trees."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        values = clf.coef_[0]
        df = pd.DataFrame({"feature": names, "coefficient": values, "importance": np.abs(values)})
    else:
        df = pd.DataFrame({"feature": names, "importance": clf.feature_importances_})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def reference_customer(X_train: pd.DataFrame) -> dict:
    """A 'typical' customer (median numbers, most common categories) used to explain predictions."""
    ref = {c: X_train[c].mode().iloc[0] for c in CATEGORICAL_FEATURES}
    ref.update({c: float(X_train[c].median()) for c in NUMERIC_FEATURES})
    return ref


def model_bundle(
    pipe: Pipeline,
    name: str,
    metrics: dict,
    cv_results: dict,
    X_train: pd.DataFrame,
    test_rows: int,
    decision_threshold: float,
) -> dict:
    """Everything the application needs, saved together as one versioned artefact."""
    return {
        "pipeline": pipe,
        "model_name": name,
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        "features": FEATURES,
        "reference_customer": reference_customer(X_train),
        "decision_threshold": decision_threshold,
        "test_metrics": metrics,
        "cv_results": cv_results,
        "train_rows": int(len(X_train)),
        "test_rows": int(test_rows),
    }
