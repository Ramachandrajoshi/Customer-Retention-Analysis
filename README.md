# AI-Powered Customer Intelligence and Retention Platform

BCA Semester 6 Major Project · Project ID BCA-S6-MAJOR-AI-001

An academic prototype that turns customer data into churn-risk scores, explanations and
retention actions. It combines business analytics, a machine-learning classifier, a layered
software design, and a containerised, cloud-ready deployment.

> Predictions are **decision support**, not guaranteed outcomes. The dataset is anonymised and used for academic purposes only.

## Features
- **KPI dashboard**: churn rate, revenue lost, satisfaction, with segment, region and age filters and churn-driver charts
- **Customer lookup / new-customer scoring**: risk score, Low/Medium/High band, top drivers ("why this score?"), and prioritised retention actions
- **Retention target list**: active customers ranked by risk, with CSV export
- **Model performance page**: metrics, confusion matrix, ROC curves, threshold trade-off
- **Prediction history** stored in SQLite
- **REST API** (FastAPI) for integration with other systems

## Project structure
```
retention_platform/
├── data/raw/customers.xlsx        supplied client dataset (copy)
├── src/churn/                     core package
│   ├── config.py                  settings from environment variables
│   ├── data.py                    schema, loading, validation, data-quality report
│   ├── analytics.py               KPIs and segment analysis
│   ├── features.py                business-rule flags
│   ├── model.py                   preprocessing pipeline, candidates, evaluation
│   ├── service.py                 prediction service (score, band, explain, recommend)
│   ├── recommend.py               retention rules
│   └── db.py                      SQLite storage
├── analysis/eda.py                exploratory analysis → reports/eda_summary.md + figures
├── analysis/train_model.py        model comparison, training, evaluation → models/ + reports/
├── app/streamlit_app.py           web user interface
├── api/main.py                    REST API
├── tests/                         pytest functional tests (TC-01 … TC-10)
├── models/churn_model.joblib      trained model artefact
├── reports/                       metrics JSON, EDA summary, figures
├── docs/                          requirements, test cases, architecture, cloud design
├── Dockerfile, docker-compose.yml, .env.example
└── requirements.txt
```

## Quick start (for evaluators)
The trained model, the dataset and all reports are in the repository, so the app runs straight after cloning. The app then opens at http://localhost:8501 on your own machine.

**Option A - Docker (simplest)**
```bash
git clone https://github.com/Ramachandrajoshi/Customer-Retention-Analysis.git
cd Customer-Retention-Analysis
docker compose up --build
```
- Web app: http://localhost:8501
- API docs: http://localhost:8000/docs

**Option B - Python (3.14 used for development)**
```powershell
git clone https://github.com/Ramachandrajoshi/Customer-Retention-Analysis.git
cd Customer-Retention-Analysis
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py      # web app -> http://localhost:8501
```

## Other commands
```powershell
python -m pytest -q                # run the 11 automated tests
uvicorn api.main:app --port 8000   # API -> http://localhost:8000/docs
python analysis/eda.py             # re-run exploratory analysis and charts (optional)
python analysis/train_model.py     # retrain, compare and evaluate models (optional)
```

## Method in brief
1. **Data**: 2,200 customers, 13 input features plus the `Churned` target. No missing values or duplicates; 29.2% churned (class imbalance).
2. **Preparation**: one-hot encoding (categories), standard scaling (numbers), six business-rule flags (e.g. satisfaction ≤ 2, app logins ≤ 5). All of this sits inside a scikit-learn Pipeline fitted on training data only. `Customer_ID` is excluded.
3. **Modelling**: stratified 80/20 split. Logistic Regression (with and without flags), Random Forest and Gradient Boosting compared with 5-fold cross-validation, using `class_weight="balanced"` for the imbalance. Chosen by best CV ROC-AUC: **Logistic Regression with business flags**.
4. **Evaluation** (held-out test set, threshold 0.5):

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.561 | 0.335 | 0.504 | 0.403 | 0.573 |

   Confusion matrix: TN 182, FP 129, FN 64, TP 65. Always guessing "no churn" would score 0.707 accuracy, so accuracy is **not** the right metric here. Recall matters most, because missing a customer who will churn costs more than one extra retention contact.

5. **Risk bands**: Low < 0.40 ≤ Medium < 0.60 ≤ High. Actual churn on the test set was Low 23.4%, Medium 31.9%, High 33.7%.

See `reports/model_metrics.json`, `reports/eda_summary.md`, `reports/figures/` and `docs/`.

## Limitations
- The dataset carries only a weak predictive signal (test AUC about 0.57), so the model ranks customers by risk rather than predicting individuals precisely.
- The business-flag cut-offs are standard business definitions, but they were picked after looking at the whole dataset in EDA, so the test result may be slightly optimistic.
- Scores in the retention-target list are for customers the model was trained on.
- No authentication, and no live CRM integration (prototype scope).

## Where to find the evidence for each workbook activity
| Activity | Evidence |
|---|---|
| 1-2 Problem, scope, requirements | `docs/requirements.md` |
| 3 Data understanding & quality | `reports/data_quality.json`, `reports/eda_summary.md` |
| 4 Exploratory analytics | `reports/eda_summary.md`, `reports/figures/01-10_*.png`, Dashboard page |
| 5 Feature preparation | `src/churn/model.py`, `src/churn/features.py` |
| 6 Model development | `analysis/train_model.py`, `reports/model_metrics.json` (cross_validation) |
| 7 Evaluation | `reports/model_metrics.json`, `reports/figures/11-14_*.png`, Model performance page |
| 8 Architecture | `docs/architecture.svg`, module layout above |
| 9 Prototype | `app/streamlit_app.py` (requirement IDs shown on each page) |
| 10 Cloud-native | `Dockerfile`, `docker-compose.yml`, `docs/cloud_deployment.md` |
| 11 Testing | `tests/test_platform.py`, `docs/test_cases.md` |
| 12 Findings | Dashboard, Model performance and Retention targets pages |

## Screenshots

### Architecture
![Architecture](reports/architecture.jpg)

### Application
| | |
|---|---|
| ![Dashboard](reports/app_screenshots/app_dashboard.jpg) Dashboard | ![Dashboard flags](reports/app_screenshots/app_dashboard_flags.jpg) Business-rule flags |
| ![Customer lookup](reports/app_screenshots/app_customer_lookup.jpg) Customer lookup | ![New customer](reports/app_screenshots/app_new_customer.jpg) Score new customer |
| ![Retention targets](reports/app_screenshots/app_retention_targets.jpg) Retention targets | ![Prediction history](reports/app_screenshots/app_prediction_history.jpg) Prediction history |
| ![Model performance](reports/app_screenshots/app_model_performance.jpg) Model performance | ![Threshold trade-off](reports/app_screenshots/app_model_threshold.jpg) Threshold trade-off |
| ![Model comparison](reports/app_screenshots/app_model_comparison.jpg) Model comparison | |

### Code and tests
Key code excerpts are in `reports/code_screenshots/`: business flags, pipeline, model split, prediction service, recommendation rules, the `/predict` endpoint and the pytest run (11 passed).

![pytest output](reports/code_screenshots/code_pytest_output.png)
