"""Streamlit user interface for the Customer Intelligence & Retention Platform.

Run:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn import analytics, config, db  # noqa: E402
from churn.data import (  # noqa: E402
    CATEGORY_VALUES,
    FEATURES,
    FRIENDLY_NAMES,
    ID_COLUMN,
    NUMERIC_RANGES,
    TARGET,
    load_customers,
)
from churn.features import FLAG_RULES, add_business_flags  # noqa: E402
from churn.service import ValidationError, get_service  # noqa: E402

st.set_page_config(page_title="Customer Retention Platform", page_icon="📉", layout="wide")

BAND_COLORS = {"High": "#c0392b", "Medium": "#e67e22", "Low": "#27ae60"}
FIG = config.FIGURES_DIR


# ---------------------------------------------------------------- data access
@st.cache_resource
def service():
    return get_service()


@st.cache_data
def customers() -> pd.DataFrame:
    """Customer table from SQLite (seeded from the supplied dataset on first run)."""
    db.seed_customers(load_customers())
    return db.load_customer_table()


@st.cache_data
def scored_customers() -> pd.DataFrame:
    return service().score_frame(customers())


@st.cache_data
def metrics_report() -> dict:
    return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))


def pct_chart(table: pd.DataFrame, x: str, title: str, overall: float):
    base = alt.Chart(table).encode(
        x=alt.X(f"{x}:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("churn_rate_pct:Q", title="Churn rate (%)"),
        tooltip=[x, "customers", "churned", "churn_rate_pct"],
    )
    bars = base.mark_bar(color="#2e86c1")
    labels = base.mark_text(dy=-8, color="#8a96a3").encode(text=alt.Text("churn_rate_pct:Q", format=".1f"))
    rule = alt.Chart(pd.DataFrame({"y": [overall]})).mark_rule(color="#c0392b", strokeDash=[5, 4]).encode(y="y:Q")
    return (bars + labels + rule).properties(title=title, height=280)


def requirement_tag(*ids):
    st.caption("Implements: " + ", ".join(ids))


# ---------------------------------------------------------------- shared result view
def show_prediction(result: dict, actual_churned=None):
    band = result["risk_band"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Churn risk score", f"{result['churn_probability'] * 100:.1f}%")
    c2.markdown(
        f"<div style='padding-top:6px'>Risk band<br><span style='font-size:1.8rem;font-weight:700;"
        f"color:{BAND_COLORS[band]}'>{band}</span></div>",
        unsafe_allow_html=True,
    )
    c3.metric("Model decision", "Likely to churn" if result["predicted_churn"] else "Likely to stay")
    if actual_churned is not None:
        st.caption(f"Historical label in dataset: {'Churned' if actual_churned else 'Retained'}")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Why this score?")
        drivers = pd.DataFrame(result["drivers"])
        if drivers.empty:
            st.info("This customer matches the typical customer profile on every field.")
        else:
            # Mixed text/number columns break Arrow serialisation, so show them as text.
            drivers["value"] = drivers["value"].map(lambda v: f"{v:g}" if isinstance(v, float) else str(v))
            drivers["typical_value"] = drivers["typical_value"].map(lambda v: f"{v:g}" if isinstance(v, float) else str(v))
            drivers["Impact (pts)"] = (drivers["impact"] * 100).round(1)
            drivers["Direction"] = drivers["impact"].map(lambda v: "Raises risk" if v > 0 else "Lowers risk")
            chart = (
                alt.Chart(drivers)
                .mark_bar()
                .encode(
                    x=alt.X("Impact (pts):Q", title="Change in risk score vs a typical customer (points)"),
                    y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                    color=alt.Color(
                        "Direction:N",
                        scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=["#c0392b", "#2e86c1"]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["label", "value", "typical_value", "Impact (pts)"],
                )
                .properties(height=46 * len(drivers) + 20)
            )
            st.altair_chart(chart, width="stretch")
            st.caption("Each bar shows how much the score would change if that one field were typical.")
    with right:
        st.subheader("Recommended actions")
        for a in result["actions"]:
            st.markdown(f"**P{a['priority']}** · {a['action']}  \n<small>Reason: {a['reason']}</small>", unsafe_allow_html=True)
    st.info(
        "Decision support only: the score ranks customers by relative risk. It is not a guaranteed outcome "
        "and should be combined with the retention team's judgement."
    )


# ---------------------------------------------------------------- pages
def page_dashboard():
    st.title("Customer KPI Dashboard")
    requirement_tag("FR-01")
    df = customers()

    f1, f2, f3 = st.columns(3)
    regions = f1.multiselect("Region", CATEGORY_VALUES["Region"])
    segments = f2.multiselect("Customer segment", CATEGORY_VALUES["Customer_Segment"])
    ages = f3.multiselect("Age group", CATEGORY_VALUES["Age_Group"])
    view = df
    if regions:
        view = view[view["Region"].isin(regions)]
    if segments:
        view = view[view["Customer_Segment"].isin(segments)]
    if ages:
        view = view[view["Age_Group"].isin(ages)]
    if view.empty:
        st.warning("No customers match the selected filters.")
        return

    overall = analytics.churn_rate(df)
    k = analytics.core_kpis(view)
    m = st.columns(6)
    m[0].metric("Customers", f"{k['total_customers']:,}")
    m[1].metric("Churned", f"{k['churned_customers']:,}")
    m[2].metric(
        "Churn rate",
        f"{k['churn_rate_pct']:.1f}%",
        delta=f"{k['churn_rate_pct'] - overall:+.1f} pts vs all" if len(view) != len(df) else None,
        delta_color="inverse",
    )
    m[3].metric("Avg monthly spend", f"₹{k['avg_monthly_spend_inr']:,.0f}")
    m[4].metric("Avg satisfaction", f"{k['avg_satisfaction']:.2f} / 5")
    m[5].metric("Monthly revenue lost", f"₹{k['monthly_revenue_lost_inr'] / 1e5:,.1f} L")

    st.divider()
    c1, c2 = st.columns(2)
    segment_dim = c1.selectbox("Compare churn by", ["Customer_Segment", "Region", "Age_Group"], format_func=FRIENDLY_NAMES.get)
    c1.altair_chart(
        pct_chart(analytics.churn_by(view, segment_dim), segment_dim, f"Churn rate by {FRIENDLY_NAMES[segment_dim].lower()}", overall),
        width="stretch",
    )
    behaviour = {
        "Satisfaction_Score": None,
        "Payment_Failures_90D": None,
        "Support_Tickets_90D": None,
        "Days_Since_Last_Purchase": ([0, 30, 60, 90, 120], ["0-30", "31-60", "61-90", "91-120"]),
        "App_Logins_30D": ([-1, 5, 15, 25, 35], ["0-5", "6-15", "16-25", "26-35"]),
        "Tenure_Months": ([0, 12, 24, 36, 48, 60], ["0-12", "13-24", "25-36", "37-48", "49-60"]),
    }
    dim = c2.selectbox("Behaviour driver", list(behaviour), format_func=FRIENDLY_NAMES.get)
    if behaviour[dim] is None:
        table, xcol = analytics.churn_by(view, dim), dim
    else:
        bins, labels = behaviour[dim]
        table, xcol = analytics.churn_by_band(view, dim, bins, labels), f"{dim}_band"
    c2.altair_chart(pct_chart(table, xcol, f"Churn rate by {FRIENDLY_NAMES[dim].lower()}", overall), width="stretch")
    st.caption("Red dashed line = overall churn rate across all customers.")

    st.subheader("Business-rule risk flags")
    flagged = add_business_flags(view)
    rows = []
    for flag, (col, op, value) in FLAG_RULES.items():
        with_flag = flagged[flagged[flag] == 1]
        without = flagged[flagged[flag] == 0]
        rows.append(
            {
                "Flag": flag.replace("_", " "),
                "Rule": f"{FRIENDLY_NAMES[col]} {op} {value}",
                "Customers flagged": len(with_flag),
                "Churn rate if flagged (%)": analytics.churn_rate(with_flag),
                "Churn rate if not (%)": analytics.churn_rate(without),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def page_lookup():
    st.title("Customer Lookup & Churn Prediction")
    requirement_tag("FR-02", "FR-03", "FR-04", "FR-06")
    df = customers()
    customer_id = st.selectbox("Customer ID", df[ID_COLUMN].tolist(), index=None, placeholder="Type or pick an ID, e.g. C00003")
    if not customer_id:
        st.info("Select a customer to see their profile, churn risk and recommended actions.")
        return
    customer = db.get_customer(customer_id)
    profile = pd.DataFrame(
        {"Field": [FRIENDLY_NAMES[f] for f in FEATURES], "Value": [str(customer[f]) for f in FEATURES]}
    )
    with st.expander("Customer profile", expanded=True):
        st.dataframe(profile, hide_index=True, width="stretch")

    if st.button("Predict churn risk", type="primary"):
        result = service().predict(customer)
        db.save_prediction(result, {f: customer[f] for f in FEATURES}, source="ui-lookup", customer_id=customer_id)
        st.session_state["lookup_result"] = (customer_id, result)
    saved = st.session_state.get("lookup_result")
    if saved and saved[0] == customer_id:
        show_prediction(saved[1], actual_churned=customer[TARGET])


def page_new_prediction():
    st.title("Score a New Customer")
    requirement_tag("FR-02", "FR-03", "FR-04", "FR-06", "FR-08")
    st.write("Enter customer attributes to estimate churn risk. Defaults are a typical customer.")
    ref = service().reference
    with st.form("new_customer"):
        c1, c2, c3 = st.columns(3)
        record = {
            "Age_Group": c1.selectbox("Age group", CATEGORY_VALUES["Age_Group"], index=CATEGORY_VALUES["Age_Group"].index(ref["Age_Group"])),
            "Region": c2.selectbox("Region", CATEGORY_VALUES["Region"], index=CATEGORY_VALUES["Region"].index(ref["Region"])),
            "Customer_Segment": c3.selectbox(
                "Customer segment", CATEGORY_VALUES["Customer_Segment"], index=CATEGORY_VALUES["Customer_Segment"].index(ref["Customer_Segment"])
            ),
        }
        numeric_inputs = [
            ("Tenure_Months", 1), ("Monthly_Spend_INR", 100), ("Transactions_90D", 1), ("Support_Tickets_90D", 1),
            ("Avg_Response_Hours", 0.5), ("Satisfaction_Score", 1), ("App_Logins_30D", 1),
            ("Days_Since_Last_Purchase", 1), ("Discount_Usage_Pct", 1), ("Payment_Failures_90D", 1),
        ]
        cols = st.columns(3)
        for i, (field, step) in enumerate(numeric_inputs):
            low, high = NUMERIC_RANGES[field]
            is_float = isinstance(step, float)
            record[field] = cols[i % 3].number_input(
                FRIENDLY_NAMES[field],
                min_value=float(low) if is_float else int(low),
                max_value=float(high) if is_float else int(high),
                value=float(ref[field]) if is_float else int(round(ref[field])),
                step=step,
            )
        submitted = st.form_submit_button("Predict churn risk", type="primary")
    if submitted:
        try:
            result = service().predict(record)
        except ValidationError as exc:
            for err in exc.errors:
                st.error(err)
            return
        db.save_prediction(result, record, source="ui-form")
        st.session_state["form_result"] = result
    if "form_result" in st.session_state:
        show_prediction(st.session_state["form_result"])


def page_at_risk():
    st.title("Retention Target List")
    requirement_tag("FR-05")
    st.write(
        "Current (not yet churned) customers ranked by churn risk score, with the business-rule flags that apply. "
        "Use this list to plan retention outreach."
    )
    scored = scored_customers()
    active = add_business_flags(scored[scored[TARGET] == 0])
    flag_cols = list(FLAG_RULES)
    active["Flags"] = active[flag_cols].apply(
        lambda r: ", ".join(f.replace("_", " ") for f in flag_cols if r[f]) or "-", axis=1
    )

    c1, c2, c3 = st.columns(3)
    bands = c1.multiselect("Risk band", ["High", "Medium", "Low"], default=["High"])
    regions = c2.multiselect("Region", CATEGORY_VALUES["Region"])
    segments = c3.multiselect("Customer segment", CATEGORY_VALUES["Customer_Segment"])
    view = active
    if bands:
        view = view[view["Risk_Band"].isin(bands)]
    if regions:
        view = view[view["Region"].isin(regions)]
    if segments:
        view = view[view["Customer_Segment"].isin(segments)]
    view = view.sort_values("Churn_Risk_Score", ascending=False)

    m = st.columns(4)
    m[0].metric("Customers in list", f"{len(view):,}")
    m[1].metric("High-risk active customers", f"{(active['Risk_Band'] == 'High').sum():,}")
    m[2].metric("Monthly spend in list", f"₹{view['Monthly_Spend_INR'].sum() / 1e5:,.1f} L")
    m[3].metric("Avg risk score", f"{view['Churn_Risk_Score'].mean() * 100:.1f}%" if len(view) else "-")

    show = view[[ID_COLUMN, "Churn_Risk_Score", "Risk_Band", "Customer_Segment", "Region", "Monthly_Spend_INR",
                 "Satisfaction_Score", "Payment_Failures_90D", "Days_Since_Last_Purchase", "Flags"]]
    st.dataframe(
        show,
        hide_index=True,
        width="stretch",
        column_config={
            "Churn_Risk_Score": st.column_config.ProgressColumn("Risk score", min_value=0.0, max_value=1.0, format="percent"),
            "Monthly_Spend_INR": st.column_config.NumberColumn("Monthly spend (₹)", format="%d"),
        },
    )
    st.download_button(
        "Download list as CSV", show.to_csv(index=False).encode("utf-8"), file_name="retention_targets.csv", mime="text/csv"
    )
    st.caption(
        "Note: these customers were part of the data the model learned from, so scores here are optimistic. "
        "In production the model would score fresh monthly data."
    )


def page_model():
    st.title("Model Performance")
    requirement_tag("FR-07")
    r = metrics_report()
    t = r["test_metrics"]
    st.write(
        f"**Selected model:** {r['chosen_model']} (version `{r['model_version']}`) · "
        f"**Selection rule:** {r['selection_rule']} · **Split:** {r['split']['train_rows']} train / "
        f"{r['split']['test_rows']} test, stratified · **Decision threshold:** {r['decision_threshold']}"
    )
    m = st.columns(5)
    m[0].metric("Accuracy", f"{t['accuracy']:.3f}", help=f"Baseline (always 'No churn'): {r['baseline_always_no_churn_accuracy']:.3f}")
    m[1].metric("Precision", f"{t['precision']:.3f}")
    m[2].metric("Recall", f"{t['recall']:.3f}")
    m[3].metric("F1-score", f"{t['f1']:.3f}")
    m[4].metric("ROC-AUC", f"{t['roc_auc']:.3f}")

    c1, c2 = st.columns(2)
    c1.image(str(FIG / "11_confusion_matrix.png"), caption="Confusion matrix (test set)")
    c2.image(str(FIG / "12_roc_curves.png"), caption="ROC curves for all candidate models (test set)")
    c1.image(str(FIG / "13_feature_importance.png"), caption="Model coefficients")
    c2.image(str(FIG / "14_threshold_tradeoff.png"), caption="Effect of the decision threshold")

    st.subheader("Candidate comparison (5-fold cross-validation on training data)")
    cv = pd.DataFrame(r["cross_validation"]).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(cv, hide_index=True, width="stretch")
    st.subheader("Actual churn by predicted risk band (test set)")
    st.dataframe(pd.DataFrame(r["test_set_churn_by_risk_band"]), hide_index=True, width="stretch")
    st.subheader("Threshold trade-off (test set)")
    st.dataframe(
        pd.DataFrame(r["threshold_tradeoff"]).drop(columns=["confusion_matrix"]), hide_index=True, width="stretch"
    )


def page_history():
    st.title("Prediction History")
    requirement_tag("FR-06")
    history = db.recent_predictions(limit=200)
    if history.empty:
        st.info("No predictions yet. Score a customer on the Lookup or New Customer page.")
        return
    st.dataframe(history, hide_index=True, width="stretch")


PAGES = {
    "Dashboard": page_dashboard,
    "Customer lookup": page_lookup,
    "Score new customer": page_new_prediction,
    "Retention targets": page_at_risk,
    "Model performance": page_model,
    "Prediction history": page_history,
}

with st.sidebar:
    st.header("Retention Platform")
    choice = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.divider()
    try:
        svc = service()
        st.caption(f"Model: {svc.model_name}  \nVersion: {svc.model_version}")
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    st.caption("Anonymised academic dataset · Predictions are decision support, not guarantees.")

PAGES[choice]()
