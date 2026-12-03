Rossmann Sales Forecasting – Versioning Workflow

1. What is versioned where

| Artifact | Size | Versioned with | Why |
|---|---|---|---|
| Code, notebooks, app.py, monitoring.py, scripts/, dvc.yaml | small | Git | normal source code |
| dataset/forecasting/xgboost_best_model.joblib | 0.5 MB | Git | read by app.py at runtime |
| dataset/forecasting/train_daily.csv, test_daily.csv | < 0.1 MB | Git | read by app.py and by monitoring |
| dataset/monitoring/ (config, prediction log, feedback log, results) | small | Git | audit trail, reviewed in pull requests |
| mlflow.db and notebooks/mlruns | small | Git | experiment results and model artifacts |
| dataset/train.csv, test.csv, store.csv, sample_submission.csv | 39.9 MB in total | DVC | raw dataset |
| dataset/cleaned/cleaned_train.zip | 7.1 MB | DVC | cleaned dataset |
| dataset/preprocessed/preprocessed_train.zip | 17.9 MB | DVC | feature-engineered dataset |
| dataset/final/final_cleaned_train.zip | 17.9 MB | DVC | final cleaned dataset |

Files that the deployed app reads stay in Git on purpose: Streamlit Community Cloud builds the app from the Git repository only, so a model or training file tracked by DVC would be missing in production. scripts/integration_check.py fails if one of them is moved to DVC.

2. One-time setup (repository owner)

pip install dvc

The files dvc.yaml, .dvc/config, .dvcignore and .gitattributes are already in the repository.

1. Choose a remote that every team member can reach and set it (the default ../dvc-storage is a folder on one machine). Examples are in .dvc/config:
   dvc remote modify storage url gdrive://<folder-id>
2. Move the large datasets from Git to DVC:
   git rm -r --cached dataset/train.csv dataset/test.csv dataset/store.csv dataset/sample_submission.csv dataset/cleaned/cleaned_train.zip dataset/preprocessed/preprocessed_train.zip dataset/final/final_cleaned_train.zip
   dvc add dataset/train.csv dataset/test.csv dataset/store.csv dataset/sample_submission.csv dataset/cleaned/cleaned_train.zip dataset/preprocessed/preprocessed_train.zip dataset/final/final_cleaned_train.zip
   git add dataset
   git commit -m "track large datasets with DVC"
3. Upload the data and publish the pointers:
   dvc push
   git push
4. Create the pipeline lock file and commit it:
   dvc repro
   git add dvc.lock dataset/monitoring
   git commit -m "add DVC pipeline lock"

The files stay in the Git history, so the repository does not get smaller. Only future versions are handled by DVC.

3. Everyday workflow

Get the data: git pull, then dvc pull.

Change a dataset:
1. Replace or edit the file.
2. dvc add <file>
3. git add <file>.dvc dataset
4. git commit -m "describe the change"
5. dvc push, then git push
6. python scripts/link_versions.py

Re-run monitoring: dvc repro runs python monitoring.py --no-fail again only when monitoring.py, train_daily.csv, prediction_log.csv or monitoring_config.json changed.

Check the whole repository: dvc status and python scripts/integration_check.py.

4. Releasing a new model

1. Train the model and log it in MLflow (experiment Rossmann_Sales_Forecasting). Note the run id.
2. Save the model as dataset/forecasting/xgboost_best_model.joblib.
3. Update dataset/monitoring/monitoring_config.json: model_version = "mlflow:<run id>" and reference_metrics = the metrics of the new run.
4. If the history behind the app changes, replace dataset/forecasting/train_daily.csv (for example with dataset/monitoring/retraining_data.csv). The app only accepts forecasts that start the day after the last date in this file.
5. git commit, then python scripts/link_versions.py, then python scripts/integration_check.py. Every check must pass.
6. git push. Streamlit redeploys from Git. Run dvc push if DVC-tracked data changed.

Run link_versions.py after committing, so the recorded commit contains the new model and data.

5. How versions are connected to experiment results

scripts/link_versions.py writes tags on the MLflow run of the deployed model (the run in monitoring_config.json):

| Tag | Content |
|---|---|
| version.model.xgboost_best_model.md5 | hash of the deployed model file |
| version.data.train_daily.md5, version.data.test_daily.md5 | hash of the forecasting data |
| version.monitoring.config.md5 | hash of the reference metrics and thresholds |
| version.dvc.<file>.md5 | hash stored in each DVC pointer file (the dataset versions) |
| version.git.commit, version.git.dirty | commit of the code, and whether there were uncommitted changes |

The hashes are md5, the same hash DVC uses, so a tag can be compared with a .dvc file directly.

Find what produced a result: open the run (mlflow ui --backend-store-uri sqlite:///mlflow.db), read the version.* tags, then
git checkout <version.git.commit>
dvc pull
reproduces the same code and data.

scripts/integration_check.py compares the tags with the files in the working tree and fails when a file changed after it was linked.

6. Notes

* .gitattributes disables line-ending conversion for CSV and JSON files. Without it Git on Windows can change the bytes of a file, and the recorded hashes would no longer match. After adding it, run git add --renormalize . once.
* The check looks for the deployed run in mlflow.db and notebooks/mlflow.db. Keep one tracking database as the source of truth.
* The version tags live in the MLflow database. Commit mlflow.db after running link_versions.py.
