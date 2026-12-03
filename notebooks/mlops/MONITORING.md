Rossmann Sales Forecasting – Monitoring Guide

1. Purpose

Monitors the deployed XGBoost model (the one loaded by app.py): it tracks forecast errors when actual sales become known, compares them with a reference, detects data drift and performance deterioration, and records a feedback entry that says whether retraining is advisable.

2. Files

| File | Role |
|---|---|
| monitoring.py | Monitoring code: metrics, drift detection, decision logic, charts, feedback log |
| notebooks/model_monitoring.ipynb | Step-by-step run on the real data, charts, and tests of the alert logic on simulated problems |
| dataset/monitoring/monitoring_config.json | Reference metrics and thresholds |
| dataset/monitoring/prediction_log.csv | Every forecast, the inputs used, and the actual sales once known |
| dataset/monitoring/feedback_log.csv | One row per monitoring run: status, action, reasons |
| dataset/monitoring/performance_by_window.csv | Metrics per weekly window |
| dataset/monitoring/drift_report.csv | Drift result per feature |
| dataset/monitoring/retraining_data.csv | Training history plus the days whose actual sales were fed back |
| dataset/monitoring/performance_charts.png, drift_chart.png | Charts |

3. Feedback loop

1. log_predictions(): when a forecast is made, store the dates, predicted sales, model inputs (Promo, SchoolHoliday, StateHoliday, DayOfWeek), the forecast origin and the model version.
2. update_actuals(): when actual sales are available, add them (and OpenStores) to the same log.
3. run_monitoring(): evaluate the log, run drift detection, decide, save results and append a row to feedback_log.csv.
4. export_retraining_data(): training data extended with the newly labelled days, used as the input of the next retraining.

4. Reference baseline

The reference is the performance logged in MLflow for the deployed model (experiment Rossmann_Sales_Forecasting, run XGBoost_Forecasting): RMSE 546,237, MAE 408,144, MAPE 10.04%, MAPE on normal days 5.98%. The notebook checks these values against mlflow.db. The seasonal naive (14d) forecast is logged next to the model forecast and shown on the RMSE chart as a second comparison.

5. Performance monitoring

* Metrics: RMSE, MAE, MAPE, MAPE on normal days (no Sundays or state holidays), and bias (mean signed error as % of actual sales; positive means the model under-predicts).
* Actual days are grouped into consecutive weekly windows (window_days = 7). Incomplete windows are shown as INCOMPLETE and are not used for decisions.
* A rolling 7-day RMSE, MAE and bias curve is also produced.

Window status

| Status | Condition |
|---|---|
| WARNING | RMSE or MAE at least 1.25 x reference, or bias of at least 5% |
| CRITICAL | RMSE or MAE at least 1.5 x reference, or bias of at least 10% |
| OK | otherwise |

The thresholds are defaults. They can be changed in monitoring_config.json.

6. Drift detection

Features: Promo, SchoolHoliday, StateHoliday, DayOfWeek (model inputs), Sales (target) and OpenStores (data coverage). The reference is the training history (train_daily.csv) and the current data is the logged window.

* Drift score: Kolmogorov-Smirnov statistic between the reference and the current window. The PSI and the mean shift are reported for information.
* A plain KS test against the whole history gives false alarms, because school holidays, sales and store coverage are seasonal and autocorrelated (about half of random 42-day windows from the training data failed it for SchoolHoliday). The score is therefore compared with the same score for every historical window of the same length. The empirical p-value is the share of historical windows that differ at least as much from the history as the current one.
* Status: DRIFT if the empirical p-value is below 0.05, WARNING if below 0.10, otherwise OK.

7. Decision

| Action | When |
|---|---|
| RETRAIN | the latest window is CRITICAL, or the last 2 complete windows are WARNING or worse |
| INVESTIGATE | the latest window is WARNING, or a model input or the target shows DRIFT |
| NONE | otherwise |

If RETRAIN is recommended and no drift is found, the reasons say so and note that the error may be horizon-related.

8. How to run

Notebook: open notebooks/model_monitoring.ipynb and run all cells (it starts from a fresh prediction log and feedback log for the demonstration).

Command line, from the project root:

python monitoring.py

Reads dataset/monitoring/prediction_log.csv, dataset/forecasting/train_daily.csv and monitoring_config.json, and writes the results, charts and a feedback row to dataset/monitoring/.

Exit code: 0 = NONE, 1 = INVESTIGATE, 2 = RETRAIN, so a scheduler or the GitHub Actions job in .github/workflows/mlops.yml can raise the alert. Add --no-fail to always exit with 0 (used by the DVC stage: dvc repro re-runs monitoring when the log, the training data, the config or monitoring.py change).

From Python, for example after each forecast made by the app:

import monitoring as mon
mon.log_predictions(predictions_df, "dataset/monitoring/prediction_log.csv", origin=last_known_date)
# later, when actuals arrive
mon.update_actuals(actuals_df, "dataset/monitoring/prediction_log.csv")
result = mon.run_monitoring("dataset/monitoring/prediction_log.csv", "dataset/forecasting/train_daily.csv", "dataset/monitoring")

9. Results on the available data

Monitoring period: 2015-06-20 to 2015-07-31, the 42 days after the training data.

| Week starting | RMSE | MAE | Bias % | Status |
|---|---|---|---|---|
| 06-20 | 63,477 | 51,111 | +0.5 | OK |
| 06-27 | 318,772 | 260,815 | -0.1 | OK |
| 07-04 | 702,217 | 607,466 | +5.7 | WARNING |
| 07-11 | 315,504 | 253,097 | +3.2 | OK |
| 07-18 | 747,975 | 649,135 | +11.4 | CRITICAL |
| 07-25 | 729,717 | 627,242 | +8.2 | CRITICAL |

* No drift was detected in the inputs or the target. SchoolHoliday shows the largest shift (+61% vs the training history), but July is a school-holiday period (about 35% and 29% of days in the same weeks of 2013 and 2014), so it is within normal variation.
* The recommended action is RETRAIN. The seasonal naive baseline had the lower weekly RMSE in two of the six weeks.
* The alert logic was also tested on simulated problems: forecasts 20% too low gave RETRAIN, sales +25% with promotions every day gave drift in Promo and Sales, and a control with 2% noise gave NONE.

10. Limitations

* The reference comes from the same 42 days used here as the monitoring period, because no later actuals exist yet. The result shows how the monitoring behaves, not proof that the model has drifted.
* The forecast is multi-step (recursive), so error grows with the forecast horizon (mean horizon 4 days in the first week, 39 in the last). With live use, compare windows at the same horizon.
* Six weekly windows are few, so the thresholds are defaults to be tuned once more history is available.
* The model forecasts the chain total, not individual stores.
