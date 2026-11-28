"""Train, compare and evaluate churn models, then save the chosen model.

Run:  python analysis/train_model.py
Outputs:
  models/churn_model.joblib          - the model artefact used by the app and API
  reports/model_metrics.json         - CV comparison + test-set metrics
  reports/figures/1x_*.png           - confusion matrix, ROC curve, feature importance, threshold trade-off
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn import config  # noqa: E402
from churn.data import load_customers  # noqa: E402
from churn.model import candidate_models, cross_validate_models, evaluate, feature_importance, model_bundle, split  # noqa: E402

FIG = config.FIGURES_DIR
FIG.mkdir(parents=True, exist_ok=True)
config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


def main():
    df = load_customers()
    X_train, X_test, y_train, y_test = split(df)
    print(f"Train rows: {len(X_train)} (churn {y_train.mean():.1%}) | Test rows: {len(X_test)} (churn {y_test.mean():.1%})")

    # 1. Compare candidates with cross-validation on the training data only.
    cv_results = cross_validate_models(X_train, y_train)
    print("\nCross-validation (training set, 5 folds):")
    for name, scores in cv_results.items():
        print(f"  {name:20s} {scores}")

    # 2. Fit every candidate and record its test performance (for the report).
    fitted, test_results = {}, {}
    for name, pipe in candidate_models().items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        proba = pipe.predict_proba(X_test)[:, 1]
        test_results[name] = evaluate(y_test, proba, 0.50)
        print(f"  test {name:40s} auc={test_results[name]['roc_auc']} recall={test_results[name]['recall']} precision={test_results[name]['precision']}")

    # 3. Choose by mean CV ROC-AUC (decided on training data, not the test set).
    chosen = max(cv_results, key=lambda n: cv_results[n]["roc_auc"])
    pipe = fitted[chosen]
    proba = pipe.predict_proba(X_test)[:, 1]
    decision_threshold = 0.50  # balanced class weights make 0.5 a recall-friendly cut-off
    metrics = evaluate(y_test, proba, decision_threshold)
    print(f"\nChosen model: {chosen}")
    print(json.dumps(metrics, indent=2))

    # Baseline for honesty: always predicting "not churned".
    baseline_accuracy = round(float(1 - y_test.mean()), 4)

    # Threshold trade-off table.
    tradeoff = [evaluate(y_test, proba, t) for t in np.round(np.arange(0.30, 0.71, 0.05), 2)]

    importance = feature_importance(pipe)

    # Do the risk bands separate customers on unseen data? (lift table, test set only)
    bands = np.where(proba >= config.HIGH_RISK_THRESHOLD, "High", np.where(proba >= config.MEDIUM_RISK_THRESHOLD, "Medium", "Low"))
    band_lift = []
    for band in ["Low", "Medium", "High"]:
        mask = bands == band
        band_lift.append(
            {
                "risk_band": band,
                "customers": int(mask.sum()),
                "actual_churned": int(y_test[mask].sum()),
                "actual_churn_rate_pct": round(float(y_test[mask].mean() * 100), 2) if mask.any() else 0.0,
            }
        )

    bundle = model_bundle(pipe, chosen, metrics, cv_results, X_train, len(X_test), decision_threshold)
    joblib.dump(bundle, config.MODEL_PATH)

    report = {
        "chosen_model": chosen,
        "model_version": bundle["model_version"],
        "selection_rule": "Highest mean 5-fold cross-validated ROC-AUC on the training set",
        "split": {"train_rows": len(X_train), "test_rows": len(X_test), "stratified": True, "random_state": config.RANDOM_STATE},
        "decision_threshold": decision_threshold,
        "test_metrics": metrics,
        "baseline_always_no_churn_accuracy": baseline_accuracy,
        "cross_validation": cv_results,
        "test_results_all_models": test_results,
        "threshold_tradeoff": tradeoff,
        "risk_bands": {"medium_from": config.MEDIUM_RISK_THRESHOLD, "high_from": config.HIGH_RISK_THRESHOLD},
        "test_set_churn_by_risk_band": band_lift,
        "feature_importance": importance.round(4).to_dict(orient="records"),
    }
    config.METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # ---- Figures ------------------------------------------------------------
    y_pred = (proba >= decision_threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Retained", "Churned"], cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"Confusion matrix - {chosen}\n(test set, threshold {decision_threshold})")
    fig.tight_layout()
    fig.savefig(FIG / "11_confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random guess")
    ax.set_title("ROC curves on the test set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "12_roc_curves.png", dpi=150)
    plt.close(fig)

    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    if "coefficient" in top:
        colors = ["#c0392b" if c > 0 else "#2e86c1" for c in top["coefficient"]]
        ax.barh(top["feature"], top["coefficient"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Coefficient (red = raises churn risk, blue = lowers it)")
    else:
        ax.barh(top["feature"], top["importance"], color="#2e86c1")
        ax.set_xlabel("Importance")
    ax.set_title(f"Top drivers - {chosen}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "13_feature_importance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ts = [r["threshold"] for r in tradeoff]
    for metric, color in [("precision", "#2e86c1"), ("recall", "#c0392b"), ("f1", "#27ae60")]:
        ax.plot(ts, [r[metric] for r in tradeoff], marker="o", label=metric.capitalize(), color=color)
    ax.set_xlabel("Probability threshold for 'will churn'")
    ax.set_ylabel("Score")
    ax.set_title("Precision / recall trade-off by threshold")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "14_threshold_tradeoff.png", dpi=150)
    plt.close(fig)

    print(f"\nBaseline accuracy (always 'No churn'): {baseline_accuracy}")
    print("\nThreshold trade-off:")
    for r in tradeoff:
        print(f"  t={r['threshold']:.2f} precision={r['precision']:.3f} recall={r['recall']:.3f} f1={r['f1']:.3f} acc={r['accuracy']:.3f}")
    print("\nActual churn by predicted risk band (test set):")
    for row in band_lift:
        print(f"  {row}")
    print("\nTop features:\n", importance.head(12).to_string(index=False))
    print(f"\nSaved model to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
