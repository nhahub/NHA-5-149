Rossmann Sales Forecasting – Final MLOps Report

1. Summary

The project forecasts total daily sales of the Rossmann chain with an XGBoost model. This report describes how the model is tracked, versioned, deployed and monitored, how the parts are connected, and when an alert has to be raised.

| Area | Tool | Main files |
|---|---|---|
| Experiment tracking | MLflow | notebooks/mlops_experiment_tracking.ipynb, mlflow.db, notebooks/mlruns |
| Deployment | Streamlit | app.py, DEPLOYMENT.md |
| Monitoring and drift detection | Python module | monitoring.py, MONITORING.md, dataset/monitoring/ |
| Data and model versioning | DVC and Git | dvc.yaml, .dvc/config, VERSIONING.md, scripts/link_versions.py |
| Integration and alerts | Python script, GitHub Actions | scripts/integration_check.py, .github/workflows/mlops.yml |

2. End-to-end workflow

```mermaid
flowchart LR
    A[Raw data<br/>DVC] --> B[Cleaning and features<br/>notebooks]
    B --> C[Daily series<br/>train_daily / test_daily]
    C --> D[XGBoost training]
    D --> E[MLflow run<br/>metrics and model]
    E --> F[xgboost_best_model.joblib<br/>Git]
    F --> G[Streamlit app<br/>forecasts]
    G --> H[Prediction log<br/>forecasts and actuals]
    H --> I[monitoring.py<br/>performance and drift]
    I --> J{Action}
    J -->|RETRAIN| D
    J -->|alert| K[GitHub job fails<br/>team notified]
    L[link_versions.py] -. hashes and commit .-> E
```

| Step | What happens | Where |
|---|---|---|
| 1 | Raw data is cleaned, features are built, sales are aggregated per day | notebooks, dataset/ |
| 2 | The model is trained and its metrics and parameters are logged | MLflow experiment Rossmann_Sales_Forecasting, run XGBoost_Forecasting |
| 3 | The model file is saved with the data it needs | dataset/forecasting/ |
| 4 | The app loads the model and forecasts recursively from the user's inputs | app.py |
| 5 | Forecasts are logged with their inputs, and actual sales are added when known | dataset/monitoring/prediction_log.csv |
| 6 | Monitoring compares recent errors with the reference, checks drift, decides an action and writes a feedback entry | monitoring.py |
| 7 | On RETRAIN, the log is merged into the training data and a new model is released | section 8 and VERSIONING.md |
| 8 | After every release the versions are linked to the MLflow run and the integration checks are run | scripts/ |

3. Model and results

Deployed run: experiment Rossmann_Sales_Forecasting, run XGBoost_Forecasting (id b262f651d8614edc9a030d6fd40fe269), XGBoost 3.4.1, MLflow 3.18.0, Python 3.13. The model file used by the app produces the same predictions as the model registered in MLflow (checked on 50 random rows).

Hold-out results (last 42 days, 2015-06-20 to 2015-07-31), from model_comparison.json:

| Model | RMSE | MAE | MAPE on normal days (%) |
|---|---|---|---|
| Seasonal naive (14d) | 527,462 | 354,693 | 5.09 |
| XGBoost (deployed) | 546,237 | 408,144 | 5.98 |
| Seasonal naive (364d) | 1,338,135 | 1,081,606 | 15.67 |
| SARIMA(1,1,1)(1,1,1,7) | 1,339,830 | 1,094,547 | 16.08 |
| Seasonal naive (7d) | 1,775,080 | 1,179,019 | 19.52 |
| ARIMA(1,1,1) | 3,058,326 | 2,148,283 | 16.19 |
| Naive (last value) | 3,512,022 | 2,507,472 | 21.49 |

On this single test window the 14-day seasonal naive baseline has a slightly lower RMSE than the deployed model. XGBoost was kept because it is much better on the two earlier validation windows (average RMSE about 0.7M against 3.1M for the baseline, see notebooks/model_comparison_final.ipynb). The result on one 42-day window is noisy: retraining XGBoost with the same parameters gives test RMSE values that differ by about 100k.

4. Deployment pipeline

* The app (app.py) is deployed on Streamlit Community Cloud from the Git repository (see DEPLOYMENT.md).
* It loads dataset/forecasting/xgboost_best_model.joblib and dataset/forecasting/train_daily.csv, takes a CSV with Date, Promo, SchoolHoliday and StateHoliday, and forecasts recursively. Forecasts must start the day after the last date in train_daily.csv.
* Because Streamlit builds from Git only, these two files are kept in Git and not in DVC.
* A release is: new model file, updated monitoring config, link_versions.py, integration_check.py, push. The checklist is in VERSIONING.md.

5. Versioning and traceability

Large datasets (raw, cleaned, preprocessed, final; about 83 MB) are versioned with DVC, everything else with Git (VERSIONING.md). scripts/link_versions.py writes the hashes of the deployed model, the forecasting data, the monitoring config and the DVC datasets, plus the git commit, as tags on the MLflow run. For any result the code and the data can be restored with git checkout and dvc pull.

Example of the tags written (values from the repository copy used for testing; run the script to get yours):

| Tag | Value |
|---|---|
| version.model.xgboost_best_model.md5 | 37cdbfc22c352b1858f0c8809fed84bc |
| version.data.train_daily.md5 | ab81941590155fc2bc2810967bd42e08 |
| version.dvc.train.csv.md5 | d47aedd9e2d580e06a6ef7ce1732e8b6 |

6. Monitoring status

Monitoring period: 2015-06-20 to 2015-07-31, the 42 days after the training data. Reference: the metrics logged in MLflow (RMSE 546,237, MAE 408,144, MAPE 10.04%).

| Week starting | RMSE | MAE | Bias % | Status |
|---|---|---|---|---|
| 06-20 | 63,477 | 51,111 | +0.5 | OK |
| 06-27 | 318,772 | 260,815 | -0.1 | OK |
| 07-04 | 702,217 | 607,466 | +5.7 | WARNING |
| 07-11 | 315,504 | 253,097 | +3.2 | OK |
| 07-18 | 747,975 | 649,135 | +11.4 | CRITICAL |
| 07-25 | 729,717 | 627,242 | +8.2 | CRITICAL |

* No drift in the inputs or the target. SchoolHoliday shifts most (+61% against the training history) but July is a school-holiday period, and the same weeks of 2013 and 2014 look similar.
* Recommended action: RETRAIN. The model under-predicts more in the later weeks.
* Caution: the reference comes from the same 42 days, and the forecast is multi-step, so error grows with the horizon. This shows how the monitoring behaves, not proof that the model has drifted. With live data, windows should be compared at the same horizon.

7. Alert policy

The thresholds below are proposed defaults. They have to be agreed by the team and are stored in dataset/monitoring/monitoring_config.json. A change is made through a pull request that also states the reason.

| Signal (weekly window) | Level | Trigger |
|---|---|---|
| RMSE | WARNING / CRITICAL | at least 1.25 x / 1.5 x the reference: 682,797 / 819,356 |
| MAE | WARNING / CRITICAL | at least 1.25 x / 1.5 x the reference: 510,180 / 612,216 |
| Bias (mean signed error as % of actual sales) | WARNING / CRITICAL | at least 5% / 10% in either direction |
| Drift in a model input or in sales | DRIFT | empirical p-value below 0.05 against the training history |

| Action | Condition |
|---|---|
| RETRAIN | the latest window is CRITICAL, or the last 2 complete windows are WARNING or worse |
| INVESTIGATE | the latest window is WARNING, or a model input or the target shows DRIFT |
| NONE | otherwise |

How the alert is triggered:
1. Each monitoring run ends with an exit code: 0 = NONE, 1 = INVESTIGATE, 2 = RETRAIN, and writes a row to dataset/monitoring/feedback_log.csv.
2. The job monitoring in .github/workflows/mlops.yml runs python monitoring.py. A non-zero exit code fails the job, and GitHub notifies the people watching the repository. The job runs on request now. To run it every Monday, remove the comment from the schedule lines once real actual sales are logged; with the current data it would report RETRAIN every week.
3. The monitoring results and charts are attached to the job as an artifact.

Response:
* INVESTIGATE: the monitoring owner reviews the charts and the drift report at the next weekly review and records the finding in the report.
* RETRAIN: the model owner prepares a challenger within the next release cycle: export the labelled days (dataset/monitoring/retraining_data.csv), retrain, and log a new MLflow run. The challenger replaces the deployed model only if its RMSE on the latest window is not worse than the deployed model. Then follow the release checklist in VERSIONING.md.

8. Performance-reporting process

1. After each batch of forecasts: log_predictions(). When actual sales arrive: update_actuals().
2. Every week: run python monitoring.py (or the GitHub job).
3. Fill in the report below and keep it with the results (for example in reports/monitoring/, one file per week).
4. If the action is not NONE, follow the response steps in section 7 and add the decision to the report.

Report template:

* Period and model: <first date> to <last date>; MLflow run <id>; train_daily hash <first 8 characters>
* Metrics: RMSE, MAE, MAPE, bias per weekly window against the reference (copy from performance_by_window.csv)
* Charts: performance_charts.png, drift_chart.png
* Status and action: OK, WARNING or CRITICAL; NONE, INVESTIGATE or RETRAIN
* Drift: features flagged and the reason
* Decision, owner and date

9. Integration checks

python scripts/integration_check.py runs these checks (exit code 1 if one fails). The same script runs in the GitHub job on every push and pull request.

| Check | What it verifies |
|---|---|
| Required files exist | app, monitoring, config, model, data and documents are present |
| app.py points to existing files | MODEL_PATH and TRAIN_PATH in app.py exist |
| Model features match app.py | same number, names and order of the 16 features |
| Deployed model equals the MLflow model | identical predictions |
| Logged forecasts are reproduced | the deployed model gives the first logged forecast |
| Prediction log is consistent | log starts after the training data; actuals and Promo match test_daily.csv |
| MLflow run matches the monitoring reference | experiment, run, status and reference metrics |
| Versions are linked to the MLflow run | version tags exist and match the files |
| Monitoring runs on the log | windows, drift and decision are produced |
| requirements.txt covers app and monitoring | streamlit, pandas, numpy, xgboost, scipy, matplotlib |
| DVC configuration | dvc.yaml, .dvc/config, .dvcignore; app inputs are not in DVC |
| DVC data and pipeline up to date | dvc status |

10. What was verified

Tested on a rebuild of the repository from the files received (app.py, DEPLOYMENT.md, mlflow.db, the MLflow model files, the datasets and the forecasting files):
* DVC: dvc add, dvc push, deleting the data and cache, dvc pull restored identical files; dvc repro ran the monitor stage.
* link_versions.py wrote 13 tags to the MLflow run.
* The 12 integration checks passed. They also failed as expected when a tracked file was edited, when the model was moved to DVC, and when a logged forecast was altered.
* The workflow file is valid YAML; its commands were run locally.

Not verified:
* The GitHub Actions run itself, the Streamlit Cloud deployment, and a shared DVC remote (the default is a local folder).
* The root requirements.txt of the real repository. The file received looks like the environment file MLflow saves with the model: it lacks streamlit and matplotlib, so the requirements check fails on it. The root file must list them.
* Which MLflow database is the real one: mlflow.db and notebooks/mlflow.db both exist in the repository.

11. Limitations and next steps

* Only 42 days with actual sales exist after the training data, so thresholds are defaults to be tuned with more history.
* The forecast is the chain total, not per store.
* Choose and set a shared DVC remote, then follow section 2 of VERSIONING.md.
* After the first real forecast batch, log it, update the actuals, and enable the weekly schedule.
