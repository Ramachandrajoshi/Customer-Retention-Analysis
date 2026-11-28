# Test Cases and Results

Automated with pytest: `python -m pytest -v` (file `tests/test_platform.py`).
Last run: 11 passed, 0 failed, 1 warning (library deprecation notice, not a defect).

| Test ID | Module | Test scenario | Expected result | Actual result | Pass/Fail |
|---|---|---|---|---|---|
| TC-01 | Data loading | Load the supplied workbook | 2,200 rows × 15 columns; target is 0/1 | 2,200 × 15; target values {0, 1} | Pass |
| TC-02 | Data quality | Run data-quality checks | No missing values, duplicate IDs, out-of-range values or unknown categories | All checks empty | Pass |
| TC-03 | Analytics | Churn-rate KPI on a known 10-row sample and on the full data | 3/10 → 30.0%; full data 643/2200 → 29.23% | 30.0% and 29.23% | Pass |
| TC-04 | Feature preparation | Check model inputs and the train/test split | Customer_ID and Churned are not model inputs; train and test rows do not overlap; flags follow their rules | As expected | Pass |
| TC-05 | Model service | Score a high-risk and a low-risk profile | Scores are within 0-1; high-risk profile scores higher; same input gives same score | As expected | Pass |
| TC-06 | Validation | Submit satisfaction = 7, region = "Mars", tenure = "abc" | Rejected with clear error messages; no prediction | ValidationError with per-field messages | Pass |
| TC-07 | Risk banding | Scores 0.39 / 0.40 / 0.599 / 0.60 | Low / Medium / Medium / High | Low / Medium / Medium / High | Pass |
| TC-08 | Recommendations | High-risk, high-spend customer with every warning sign; and a healthy low-risk customer | First: rules R0-R6 all fire, top action priority 1. Second: only the standard band action | As expected | Pass |
| TC-09 | Database | Seed customers twice, look up C00003, save a prediction, read history | 2,200 rows (no duplicates); C00003 region = Central; saved prediction is the latest in history | As expected | Pass |
| TC-10 | API | `/health`, valid `/predict`, invalid `/predict`, known and unknown customer | 200 ok; 200 with score/band/actions; 422; 200; 404 | 200, 200, 422, 200, 404 | Pass |
| Extra | Model quality gate | Evaluate the saved model on the held-out test set | ROC-AUC > 0.55 (better than chance); High band churns more than Low band | AUC 0.573; High 33.7% vs Low 23.4% | Pass |

## Defects and limitations found during development and testing

| # | Finding | Action taken |
|---|---|---|
| D1 | Recommendation reasons showed counts as decimals ("4.0 payment failures") | Changed the number formatting in `recommend.py`. Fixed |
| D2 | The first Random Forest gave scores squeezed into about 0.30-0.70, so the High band (≥ 0.60) was almost empty | Compared models with cross-validation and picked band cut-offs (0.40 / 0.60) from the selected model's score distribution. Documented |
| D3 | Predictive signal in the dataset is weak: test ROC-AUC 0.57, and accuracy (0.56) is below the 0.71 you get by always guessing "no churn" | Reported honestly. Recall is the main metric because a missed churner costs more than an extra contact. The tool is a prioritisation aid, not an exact predictor. Documented |
| D4 | The retention-target list scores customers the model was trained on, so those scores are optimistic | A warning is shown on the page. In production, fresh monthly data would be scored. Documented |
| D5 | Cross-validation AUC (0.648) is higher than test AUC (0.573) | Difference is within the noise expected from a 440-row test set (about ±0.03 standard error) and from 5 CV folds. Documented |
