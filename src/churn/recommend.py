"""Rule-based retention recommendations.

The model says *how likely* a customer is to churn; these rules say *what to
do about it*. Rules are deliberately simple and transparent so a retention
team can audit and change them. They are decision support, not automation.
"""
from __future__ import annotations

HIGH_VALUE_SPEND_INR = 7000

# (rule id, condition, action, reason). Conditions read the raw customer record.
RULES = [
    (
        "R1",
        lambda c: c["Satisfaction_Score"] <= 2,
        "Service-recovery call from a customer success agent within 48 hours; log the root cause.",
        "Low satisfaction score ({Satisfaction_Score:g}/5)",
    ),
    (
        "R2",
        lambda c: c["Payment_Failures_90D"] >= 2,
        "Payment assistance: prompt to update the payment method and offer autopay/UPI alternatives with a short grace period.",
        "{Payment_Failures_90D:g} payment failures in 90 days",
    ),
    (
        "R3",
        lambda c: c["Support_Tickets_90D"] >= 4 or c["Avg_Response_Hours"] > 24,
        "Move to the priority support queue, close open tickets and follow up to confirm resolution.",
        "{Support_Tickets_90D:g} support tickets / {Avg_Response_Hours:g}h average response",
    ),
    (
        "R4",
        lambda c: c["Days_Since_Last_Purchase"] > 60,
        "Win-back message with personalised product suggestions based on past purchases.",
        "{Days_Since_Last_Purchase:g} days since last purchase",
    ),
    (
        "R5",
        lambda c: c["App_Logins_30D"] <= 5,
        "Re-engagement nudges (app notification / email) highlighting features the customer has not used.",
        "Only {App_Logins_30D:g} app logins in 30 days",
    ),
    (
        "R6",
        lambda c: c["Tenure_Months"] <= 12,
        "First-year onboarding check-in and an early loyalty milestone reward.",
        "New customer ({Tenure_Months:g} months tenure)",
    ),
]

BAND_ACTION = {
    "High": ("Priority outreach: contact within 7 days.", 1),
    "Medium": ("Add to the next targeted retention campaign.", 2),
    "Low": ("Standard engagement; re-score monthly.", 3),
}


def recommend_actions(customer: dict, risk_band: str) -> list[dict]:
    """Return retention actions ordered by priority (1 = most urgent)."""
    band_text, band_priority = BAND_ACTION[risk_band]
    actions = [{"rule": "BAND", "priority": band_priority, "action": band_text, "reason": f"{risk_band} churn risk"}]

    if risk_band == "High" and customer["Monthly_Spend_INR"] >= HIGH_VALUE_SPEND_INR:
        actions.append(
            {
                "rule": "R0",
                "priority": 1,
                "action": "High-value customer: assign a named account manager.",
                "reason": f"Monthly spend INR {customer['Monthly_Spend_INR']:,.0f}",
            }
        )

    for rule_id, condition, action, reason in RULES:
        if condition(customer):
            actions.append(
                {
                    "rule": rule_id,
                    # Behavioural fixes are more urgent when overall risk is higher.
                    "priority": band_priority,
                    "action": action,
                    "reason": reason.format(**customer),
                }
            )
    return sorted(actions, key=lambda a: a["priority"])
