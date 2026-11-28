# Requirements

FR-01 to FR-03 and NFR-01 to NFR-02 come from the supplied requirements template.
The rest were added during requirements engineering.

## Functional requirements

| ID | Requirement (observable behaviour) | Acceptance criteria | Implemented in |
|---|---|---|---|
| FR-01 | Dashboard displays core customer KPIs | Shows total customers, churned customers, churn rate, average spend, average satisfaction and monthly revenue lost. With no filters it shows 2,200 customers and a 29.2% churn rate, and filters by region, segment and age group change the figures | `app/streamlit_app.py` → Dashboard |
| FR-02 | System accepts customer attributes for churn prediction | A user can enter all 13 attributes in a form, pick an existing customer ID, or POST JSON to `/predict` | Score new customer, Customer lookup, `api/main.py` |
| FR-03 | System returns churn-risk output | Every prediction returns a 0-1 risk score, a Low/Medium/High band, a yes/no model decision and the top 5 drivers | `src/churn/service.py` |
| FR-04 | System recommends retention actions | Each prediction lists prioritised actions with the rule that triggered them (R0-R6 + band action) | `src/churn/recommend.py` |
| FR-05 | System lists at-risk active customers | Current customers can be ranked by risk score, filtered by band, region and segment, and downloaded as CSV | Retention targets page |
| FR-06 | System records prediction history | Each prediction is stored with a timestamp, source, score, band and model version, and appears on the History page | `src/churn/db.py`, History page |
| FR-07 | System shows model evaluation evidence | Shows accuracy, precision, recall, F1, ROC-AUC, the confusion matrix, the CV comparison and the threshold trade-off | Model performance page |
| FR-08 | System rejects invalid input | An out-of-range value (e.g. satisfaction 7) or an unknown category returns a clear error and no prediction (HTTP 422 in the API) | `src/churn/data.py::validate_customer`, API schema |

## Non-functional requirements

| ID | Requirement | Why it matters | How it is met / measured |
|---|---|---|---|
| NFR-01 | Application should respond reliably under normal academic demo load | Users will not trust or adopt a slow or failing tool | The model loads once per process (cached). Measured on a laptop: about 33 ms per prediction including the explanation, and about 26 ms to score all 2,200 customers. There is a health-check endpoint |
| NFR-02 | Solution should avoid exposing personally identifiable information | Customer data is sensitive (privacy law, trust) | Only anonymised IDs and behavioural fields are stored. There are no names, emails or phone numbers, and the prediction log stores model inputs only |
| NFR-03 | Maintainability | The model and rules will change over time | Separate UI, service, model and data modules; settings come from environment variables; automated tests |
| NFR-04 | Portability / cloud readiness | It must run the same way on a laptop and in the cloud | Docker image, docker-compose, configuration through environment variables |
| NFR-05 | Transparency | Retention staff must understand and question each score | What-if explanation per customer, visible rules, and a decision-support disclaimer on every result |

## Out of scope for the prototype
- Live integration with a real CRM, billing or marketing system (the API is the integration point).
- User login and role-based access (would be needed in production).
- Automatic sending of retention offers. The system recommends and people decide.
- Scheduled retraining and drift monitoring (described in `cloud_deployment.md`, not built).
