#!/usr/bin/env python3
"""
Integration checks for the Rossmann forecasting repository.

Verifies that the Streamlit app, the saved model, the data, MLflow, monitoring and DVC agree with each other.
Run from anywhere:  python scripts/integration_check.py
Exit code: 0 = no FAIL (WARN allowed), 1 = at least one FAIL.
"""

import ast
import glob
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPERIMENT = "Rossmann_Sales_Forecasting"
RUN_NAME = "XGBoost_Forecasting"
MODEL = ROOT / "dataset" / "forecasting" / "xgboost_best_model.joblib"
TRAIN = ROOT / "dataset" / "forecasting" / "train_daily.csv"
TEST = ROOT / "dataset" / "forecasting" / "test_daily.csv"
LOG = ROOT / "dataset" / "monitoring" / "prediction_log.csv"
CONFIG = ROOT / "dataset" / "monitoring" / "monitoring_config.json"

results = []


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(name):
    """Register a check. The function returns (status, detail); an exception becomes FAIL."""
    def wrap(fn):
        try:
            status, detail = fn()
        except Exception as exc:                       # a broken check is a failed check
            status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
        results.append((status, name, detail))
        return fn
    return wrap


def mlflow_db():
    """The tracking database that holds the deployed run (root or notebooks/)."""
    config = json.loads(CONFIG.read_text())
    run_id = config["model_version"].split(":")[-1]
    candidates = [ROOT / "mlflow.db", ROOT / "notebooks" / "mlflow.db"]
    for db in candidates:
        if db.exists():
            con = sqlite3.connect(db)
            if con.execute("select 1 from runs where run_uuid = ?", (run_id,)).fetchone():
                return con, db, run_id
            con.close()
    raise FileNotFoundError(f"run {run_id} not found in {[str(p.relative_to(ROOT)) for p in candidates if p.exists()]}")


# ------------------------------------------------------------------ repository layout
@run("Required files exist")
def _():
    required = ["app.py", "monitoring.py", "requirements.txt", "DEPLOYMENT.md", "MONITORING.md",
                "dataset/forecasting/train_daily.csv", "dataset/forecasting/xgboost_best_model.joblib",
                "dataset/monitoring/monitoring_config.json", "dataset/monitoring/prediction_log.csv"]
    missing = [p for p in required if not (ROOT / p).exists()]
    return ("FAIL", "missing: " + ", ".join(missing)) if missing else ("PASS", f"{len(required)} files found")


# ------------------------------------------------------------------ app <-> model <-> data
@run("app.py points to existing model and data files")
def _():
    src = (ROOT / "app.py").read_text()
    data_dir = re.search(r'DATA_DIR\s*=\s*BASE_DIR\s*/\s*"([^"]+)"\s*/\s*"([^"]+)"', src)
    model = re.search(r'MODEL_PATH\s*=\s*DATA_DIR\s*/\s*"([^"]+)"', src)
    train = re.search(r'TRAIN_PATH\s*=\s*DATA_DIR\s*/\s*"([^"]+)"', src)
    if not (data_dir and model and train):
        return "FAIL", "could not read MODEL_PATH / TRAIN_PATH from app.py"
    base = ROOT / data_dir.group(1) / data_dir.group(2)
    missing = [p for p in (model.group(1), train.group(1)) if not (base / p).exists()]
    if missing:
        return "FAIL", f"app.py expects {missing} in {base.relative_to(ROOT)}"
    same = (base / model.group(1)) == MODEL and (base / train.group(1)) == TRAIN
    return ("PASS", f"{model.group(1)} and {train.group(1)}") if same else ("WARN", "app.py uses other files than the checks assume")


@run("Model features match the features defined in app.py")
def _():
    import joblib
    tree = ast.parse((ROOT / "app.py").read_text())
    cols = next(ast.literal_eval(n.value) for n in ast.walk(tree)
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "feature_cols")
    model = joblib.load(MODEL)
    names = [str(c) for c in getattr(model, "feature_names_in_", [])]
    if model.n_features_in_ != len(cols):
        return "FAIL", f"model has {model.n_features_in_} features, app.py {len(cols)}"
    if names and names != cols:
        return "FAIL", "feature names or order differ between model and app.py"
    return "PASS", f"{len(cols)} features, same names and order"


@run("Deployed model equals the model registered in MLflow")
def _():
    import joblib
    import xgboost as xgb
    files = glob.glob(str(ROOT / "notebooks" / "mlruns" / "*" / "models" / "*" / "artifacts" / "model.ubj"))
    if not files:
        return "WARN", "no MLflow model artifact (model.ubj) found in notebooks/mlruns"
    deployed = joblib.load(MODEL)
    registered = xgb.XGBRegressor()
    registered.load_model(files[0])
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0.5, 1.5, (50, deployed.n_features_in_)) * 1000, columns=list(deployed.feature_names_in_))
    same = np.allclose(deployed.predict(X), registered.predict(X), rtol=1e-4)
    return ("PASS", "identical predictions on 50 random rows") if same else ("FAIL", "predictions differ")


@run("Logged forecasts are reproduced by the deployed model")
def _():
    import joblib
    log = pd.read_csv(LOG, parse_dates=["Date"]).sort_values("Date")
    train = pd.read_csv(TRAIN, index_col="Date", parse_dates=True).sort_index()
    model = joblib.load(MODEL)
    row = log.iloc[0]
    d, h = row["Date"], train["Sales"]
    x = {"Year": d.year, "Month": d.month, "Day": d.day, "DayOfYear": d.dayofyear, "WeekOfYear": int(d.isocalendar().week),
         "IsWeekend": int(d.dayofweek >= 5), "DayOfWeek": d.dayofweek + 1, "Promo": row["Promo"],
         "SchoolHoliday": row["SchoolHoliday"], "StateHoliday": row["StateHoliday"],
         "Sales_lag_1": h.iloc[-1], "Sales_lag_7": h.iloc[-7], "Sales_lag_14": h.iloc[-14], "Sales_lag_28": h.iloc[-28],
         "Sales_roll_mean_7": h.iloc[-7:].mean(), "Sales_roll_mean_14": h.iloc[-14:].mean()}
    pred = float(model.predict(pd.DataFrame([x])[list(model.feature_names_in_)])[0])
    ok = abs(pred - row["Predicted_Sales"]) <= 1e-3 * abs(pred)
    return ("PASS", f"first forecast {pred:,.0f} matches the log") if ok else ("FAIL", f"model gives {pred:,.0f}, log has {row['Predicted_Sales']:,.0f}")


@run("Prediction log is consistent with the data")
def _():
    log = pd.read_csv(LOG, parse_dates=["Date"]).sort_values("Date")
    train = pd.read_csv(TRAIN, index_col="Date", parse_dates=True)
    test = pd.read_csv(TEST, index_col="Date", parse_dates=True)
    problems = []
    if log["Date"].min() != train.index.max() + pd.Timedelta(days=1):
        problems.append("log does not start right after the training data")
    joined = log.set_index("Date").join(test[["Sales", "Promo"]].add_prefix("Test_"), how="left")
    known = joined["Actual_Sales"].notna()
    if (joined.loc[known, "Actual_Sales"] != joined.loc[known, "Test_Sales"]).any():
        problems.append("logged actuals differ from test_daily.csv")
    if (joined["Promo"] != joined["Test_Promo"]).any():
        problems.append("logged Promo differs from test_daily.csv")
    return ("FAIL", "; ".join(problems)) if problems else ("PASS", f"{len(log)} logged days, {int(known.sum())} with actuals")


# ------------------------------------------------------------------ MLflow <-> monitoring <-> versions
@run("MLflow run matches the monitoring reference")
def _():
    con, db, run_id = mlflow_db()
    exp = con.execute("select e.name from experiments e join runs r on r.experiment_id = e.experiment_id where r.run_uuid = ?", (run_id,)).fetchone()[0]
    status, name = con.execute("select status, name from runs where run_uuid = ?", (run_id,)).fetchone()
    metrics = dict(con.execute("select key, value from metrics where run_uuid = ?", (run_id,)).fetchall())
    ref = json.loads(CONFIG.read_text())["reference_metrics"]
    pairs = [("RMSE", "RMSE"), ("MAE", "MAE"), ("MAPE_%", "MAPE"), ("MAPE_normal_%", "Normal_Days_MAPE")]
    off = [a for a, b in pairs if abs(ref[a] - metrics[b]) > 0.005 * max(1, abs(ref[a]))]
    if exp != EXPERIMENT or name != RUN_NAME or status != "FINISHED":
        return "FAIL", f"run is {exp}/{name}/{status}"
    return ("FAIL", f"reference differs from MLflow for {off}") if off else ("PASS", f"{db.relative_to(ROOT)}, run {run_id[:8]}, RMSE {metrics['RMSE']:,.0f}")


@run("Model and dataset versions are linked to the MLflow run")
def _():
    con, db, run_id = mlflow_db()
    tags = dict(con.execute("select key, value from tags where run_uuid = ?", (run_id,)).fetchall())
    expected = {"version.model.xgboost_best_model.md5": MODEL, "version.data.train_daily.md5": TRAIN,
                "version.data.test_daily.md5": TEST, "version.monitoring.config.md5": CONFIG}
    missing = [k for k in expected if k not in tags]
    if missing:
        return "WARN", "no version tags yet: run  python scripts/link_versions.py"
    stale = [k for k, p in expected.items() if tags[k] != md5(p)]
    return ("FAIL", f"files changed since they were linked: {stale}. Run scripts/link_versions.py again")  if stale else ("PASS", f"{len(expected)} hashes match, git commit {tags.get('version.git.commit', '?')[:8]}")


@run("Monitoring runs on the prediction log")
def _():
    import monitoring as mon
    cfg = mon.load_config(CONFIG)
    log = mon.read_log(LOG)
    windows = mon.evaluate_log(log, cfg)
    drift = mon.drift_report(pd.read_csv(TRAIN, index_col="Date", parse_dates=True), log.rename(columns={"Actual_Sales": "Sales"}), cfg)
    decision = mon.retraining_decision(windows, drift, cfg)
    return "PASS", f"{len(windows)} windows, {len(drift)} features checked, action {decision['action']}"


# ------------------------------------------------------------------ environment and DVC
@run("requirements.txt covers the app and monitoring")
def _():
    reqs = [l.strip().lower() for l in (ROOT / "requirements.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    names = {re.split(r"[=<>~! \[]", l)[0] for l in reqs}
    if "streamlit" not in names:
        return "FAIL", "streamlit is missing: the app cannot run on Streamlit Community Cloud"
    needs = {"pandas", "numpy", "xgboost", "scipy", "matplotlib"}
    if not ({"scikit-learn", "joblib"} & names):
        needs |= {"scikit-learn"}
    missing = sorted(needs - names)
    if missing:
        return "WARN", f"not listed: {', '.join(missing)}"
    pin = next((l for l in reqs if l.startswith("xgboost==")), None)
    if pin:
        import xgboost
        if pin.split("==")[1] != xgboost.__version__:
            return "WARN", f"requirements pin {pin} but xgboost {xgboost.__version__} is installed"
    return "PASS", f"{len(names)} packages listed"


@run("DVC configuration")
def _():
    missing = [p for p in ("dvc.yaml", ".dvc/config", ".dvcignore") if not (ROOT / p).exists()]
    if missing:
        return "FAIL", "missing: " + ", ".join(missing)
    # files that the deployed app reads from Git must not be moved into DVC
    on_dvc = [p.name for p in (MODEL, TRAIN) if (p.parent / (p.name + ".dvc")).exists()]
    if on_dvc:
        return "FAIL", f"{on_dvc} are tracked by DVC, but Streamlit Cloud only gets what is in Git"
    return "PASS", "dvc.yaml, .dvc/config, .dvcignore present; app inputs stay in Git"


@run("DVC data and pipeline are up to date")
def _():
    if shutil.which("dvc") is None:
        return "WARN", "dvc is not installed, skipped"
    out = subprocess.run(["dvc", "status"], cwd=ROOT, capture_output=True, text=True)
    text = (out.stdout + out.stderr).strip()
    if out.returncode != 0:
        return "WARN", text.splitlines()[-1] if text else "dvc status failed"
    return ("PASS", "Data and pipelines are up to date") if "up to date" in text else ("WARN", "changes not committed to DVC: " + text.replace("\n", " ")[:200])


if __name__ == "__main__":
    width = max(len(n) for _, n, _ in results)
    for status, name, detail in results:
        print(f"[{status}] {name.ljust(width)}  {detail}")
    counts = {s: sum(1 for r in results if r[0] == s) for s in ("PASS", "WARN", "FAIL")}
    print(f"\n{counts['PASS']} passed, {counts['WARN']} warnings, {counts['FAIL']} failed")
    sys.exit(1 if counts["FAIL"] else 0)
