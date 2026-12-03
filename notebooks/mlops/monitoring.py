"""
Model monitoring and drift detection for the Rossmann sales forecasting model.

Workflow
  1. log_predictions()   - store forecasts (and the inputs used) when they are made
  2. update_actuals()    - add actual sales when they become available
  3. run_monitoring()    - performance vs reference, drift detection, retraining decision,
                           charts, and a feedback log entry
  4. export_retraining_data() - training data extended with the newly labelled days

Run from the project root:  python monitoring.py   (exit code 0 = NONE, 1 = INVESTIGATE, 2 = RETRAIN)
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

DEFAULT_CONFIG = {
    "model_version": "mlflow:b262f651d8614edc9a030d6fd40fe269",
    # Expected performance of the deployed model: metrics logged in MLflow
    # (experiment Rossmann_Sales_Forecasting, run XGBoost_Forecasting) on the 42-day hold-out.
    "reference_metrics": {"RMSE": 546237.24, "MAE": 408144.28, "MAPE_%": 10.04, "MAPE_normal_%": 5.98},
    "window_days": 7,
    "thresholds": {
        "error_ratio_warning": 1.25,     # window RMSE or MAE >= 1.25 x reference
        "error_ratio_critical": 1.50,
        "bias_pct_warning": 5.0,         # mean signed error as % of actual sales
        "bias_pct_critical": 10.0,
        "drift_pvalue_alert": 0.05,      # empirical p-value of the drift score
        "drift_pvalue_warning": 0.10,
        "min_null_windows": 20,
    },
    "retrain": {"consecutive_windows": 2},
    "drift_features": {
        "Promo": "model input",
        "SchoolHoliday": "model input",
        "StateHoliday": "model input",
        "DayOfWeek": "model input",
        "Sales": "target",
        "OpenStores": "data coverage",
    },
}

LOG_COLUMNS = ["Date", "Horizon", "Predicted_Sales", "Baseline_Sales", "Promo", "SchoolHoliday",
               "StateHoliday", "DayOfWeek", "Actual_Sales", "OpenStores", "ModelVersion"]
LEVEL_NAMES = {0: "OK", 1: "WARNING", 2: "CRITICAL"}


def load_config(path=None):
    """Default configuration, overridden by a JSON file if one is given."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path and Path(path).exists():
        user = json.loads(Path(path).read_text())
        for key, value in user.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    return cfg


def save_config(cfg, path):
    Path(path).write_text(json.dumps(cfg, indent=2))


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------

def forecast_metrics(actual, predicted, normal=None):
    """RMSE, MAE, MAPE and signed bias (positive = model under-predicts)."""
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    e = a - p
    out = {"RMSE": float(np.sqrt(np.mean(e ** 2))),
           "MAE": float(np.mean(np.abs(e))),
           "MAPE_%": float(np.mean(np.abs(e)[a > 0] / a[a > 0]) * 100),
           "Bias_%": float(e.sum() / a.sum() * 100)}
    if normal is not None:
        n = np.asarray(normal, bool) & (a > 0)
        out["MAPE_normal_%"] = float(np.mean(np.abs(e)[n] / a[n]) * 100) if n.any() else np.nan
    return out


# ------------------------------------------------------------------
# Prediction log and feedback
# ------------------------------------------------------------------

def read_log(log_path):
    return pd.read_csv(log_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)


def log_predictions(predictions, log_path, origin, model_version=None):
    """Store forecasts. `predictions` needs Date and Predicted_Sales; it may also contain the model inputs
    (Promo, SchoolHoliday, StateHoliday, DayOfWeek) and Baseline_Sales. `origin` is the last date with known sales."""
    model_version = model_version or DEFAULT_CONFIG["model_version"]
    new = predictions.copy()
    new["Date"] = pd.to_datetime(new["Date"])
    new["Horizon"] = (new["Date"] - pd.Timestamp(origin)).dt.days
    new["ModelVersion"] = model_version
    for col in LOG_COLUMNS:
        if col not in new:
            new[col] = np.nan
    new = new[LOG_COLUMNS].set_index("Date")
    log_path = Path(log_path)
    if log_path.exists():                       # keep actuals already stored for these dates
        new = new.combine_first(read_log(log_path).set_index("Date"))
    new = new.sort_index().reset_index()[LOG_COLUMNS]
    new.to_csv(log_path, index=False)
    return new


def update_actuals(actuals, log_path):
    """Add actual sales (columns Date, Sales and optionally OpenStores) to the prediction log."""
    log = read_log(log_path).set_index("Date")
    act = actuals.copy()
    act["Date"] = pd.to_datetime(act["Date"])
    act = act.set_index("Date")
    hit = log.index.intersection(act.index)
    if len(hit) == 0:
        raise ValueError("None of the actuals match dates in the prediction log.")
    log.loc[hit, "Actual_Sales"] = act.loc[hit, "Sales"].astype(float)
    if "OpenStores" in act:
        log.loc[hit, "OpenStores"] = act.loc[hit, "OpenStores"].astype(float)
    log.reset_index().to_csv(log_path, index=False)
    return len(hit)


def export_retraining_data(train, log, out_path=None):
    """Training history extended with the days whose actual sales were fed back through the log."""
    cols = ["Date", "Sales", "Promo", "SchoolHoliday", "StateHoliday", "DayOfWeek", "OpenStores"]
    old = train.reset_index() if "Date" not in train.columns else train.copy()
    old = old[cols].assign(Source="train")
    new = log.dropna(subset=["Actual_Sales"]).rename(columns={"Actual_Sales": "Sales"})[cols].assign(Source="feedback")
    out = (pd.concat([old, new]).drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True))
    if out_path:
        out.to_csv(out_path, index=False)
    return out


def append_feedback(path, decision, windows, drift, model_version):
    """One row per monitoring run: what was found and what action is recommended."""
    last = windows[windows["Complete"]].tail(1)
    row = {"run_time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
           "model_version": model_version,
           "latest_window_end": str(last["End"].iloc[0].date()) if len(last) else "",
           "latest_window_status": last["Status"].iloc[0] if len(last) else "",
           "drift_flags": int(((drift["Status"] == "DRIFT") & drift["Group"].isin(["model input", "target"])).sum()),
           "action": decision["action"],
           "reasons": " | ".join(decision["reasons"])}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not Path(path).exists(), index=False)
    return row


# ------------------------------------------------------------------
# Performance monitoring
# ------------------------------------------------------------------

def _classify(row, th):
    level, reasons = 0, []
    ratio = max(row["RMSE_ratio"], row["MAE_ratio"])
    if ratio >= th["error_ratio_critical"]:
        level = 2; reasons.append(f"error {ratio:.2f}x reference")
    elif ratio >= th["error_ratio_warning"]:
        level = 1; reasons.append(f"error {ratio:.2f}x reference")
    bias = row["Bias_%"]
    direction = "under-predicting" if bias > 0 else "over-predicting"
    if abs(bias) >= th["bias_pct_critical"]:
        level = 2; reasons.append(f"{direction} by {abs(bias):.1f}%")
    elif abs(bias) >= th["bias_pct_warning"]:
        level = max(level, 1); reasons.append(f"{direction} by {abs(bias):.1f}%")
    return level, "; ".join(reasons)


def evaluate_log(log, cfg):
    """Metrics per consecutive window of `window_days` days (days with known actuals only)."""
    known = log.dropna(subset=["Actual_Sales"]).sort_values("Date")
    w, ref, th = cfg["window_days"], cfg["reference_metrics"], cfg["thresholds"]
    columns = ["Window", "Start", "End", "Days", "Complete", "Mean_Horizon", "RMSE", "MAE", "MAPE_%", "MAPE_normal_%",
               "Bias_%", "RMSE_ratio", "MAE_ratio", "Baseline_RMSE", "Level", "Status", "Reasons"]
    if known.empty:
        return pd.DataFrame(columns=columns)
    known = known.assign(Window=((known["Date"] - known["Date"].min()).dt.days // w) + 1)
    rows = []
    for win, g in known.groupby("Window"):
        normal = None
        if g[["DayOfWeek", "StateHoliday"]].notna().all().all():
            normal = (g["DayOfWeek"] != 7) & (g["StateHoliday"] < 0.5)          # excludes Sundays and state holidays
        m = forecast_metrics(g["Actual_Sales"], g["Predicted_Sales"], normal)
        row = {"Window": int(win), "Start": g["Date"].min(), "End": g["Date"].max(), "Days": len(g),
               "Complete": len(g) >= w, "Mean_Horizon": g["Horizon"].mean(), **m,
               "RMSE_ratio": m["RMSE"] / ref["RMSE"], "MAE_ratio": m["MAE"] / ref["MAE"]}
        if g["Baseline_Sales"].notna().all():
            row["Baseline_RMSE"] = forecast_metrics(g["Actual_Sales"], g["Baseline_Sales"])["RMSE"]
        if row["Complete"]:
            level, reasons = _classify(row, th)
            row.update(Level=level, Status=LEVEL_NAMES[level], Reasons=reasons)
        else:
            row.update(Level=0, Status="INCOMPLETE", Reasons=f"only {len(g)} days")
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=columns)


def rolling_performance(log, cfg, window=None):
    """Trailing-window RMSE, MAE and bias for every day with enough history."""
    window = window or cfg["window_days"]
    k = log.dropna(subset=["Actual_Sales"]).sort_values("Date").set_index("Date")
    err = k["Actual_Sales"] - k["Predicted_Sales"]
    out = pd.DataFrame({"RMSE": np.sqrt((err ** 2).rolling(window).mean()),
                        "MAE": err.abs().rolling(window).mean(),
                        "Bias_%": err.rolling(window).sum() / k["Actual_Sales"].rolling(window).sum() * 100})
    return out.dropna()


# ------------------------------------------------------------------
# Drift detection
# ------------------------------------------------------------------

def psi(reference, current, bins=5, eps=1e-4):
    """Population Stability Index (magnitude of the shift; >0.1 moderate, >0.25 large)."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    if len(np.unique(ref)) <= bins:
        cats = np.union1d(np.unique(ref), np.unique(cur))
        r = np.array([(ref == c).mean() for c in cats]); c = np.array([(cur == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref); c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(((c - r) * np.log(c / r)).sum())


def drift_report(reference, current, cfg, stride=7):
    """Compare the current window with the reference history, feature by feature.

    The drift score is the Kolmogorov-Smirnov statistic. Because daily sales, holidays and store coverage are
    seasonal and autocorrelated, a plain KS test against the whole history raises false alarms. Instead the score
    is compared with the same score for every historical window of the same length (empirical null):
    empirical_p = share of historical windows that look at least as different from the history as the current one.
    """
    th = cfg["thresholds"]
    rows = []
    for name, group in cfg["drift_features"].items():
        ref = reference[name].dropna().to_numpy(float)
        cur = current[name].dropna().to_numpy(float)
        if len(cur) == 0:
            continue
        ks = stats.ks_2samp(ref, cur).statistic
        w = len(cur)
        null = np.array([stats.ks_2samp(ref, ref[i:i + w]).statistic for i in range(0, len(ref) - w + 1, stride)])
        if len(null) < th["min_null_windows"]:
            p, p95, status = np.nan, np.nan, "N/A"
        else:
            p, p95 = (1 + (null >= ks).sum()) / (1 + len(null)), float(np.percentile(null, 95))
            status = "DRIFT" if p < th["drift_pvalue_alert"] else "WARNING" if p < th["drift_pvalue_warning"] else "OK"
        ref_mean, cur_mean = ref.mean(), cur.mean()
        rows.append({"Feature": name, "Group": group, "Ref_mean": ref_mean, "Cur_mean": cur_mean,
                     "Mean_shift_%": (cur_mean / ref_mean - 1) * 100 if ref_mean else np.nan,
                     "PSI": psi(ref, cur), "KS": ks, "KS_p95_history": p95, "Empirical_p": p, "Status": status})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Decision
# ------------------------------------------------------------------

def retraining_decision(windows, drift, cfg):
    """RETRAIN, INVESTIGATE or NONE, with the reasons."""
    n_required = cfg["retrain"]["consecutive_windows"]
    complete = windows[windows["Complete"]]
    action, reasons = "NONE", []
    if len(complete):
        levels = complete["Level"].tolist()
        trailing = 0
        for level in reversed(levels):
            if level < 1:
                break
            trailing += 1
        last = complete.iloc[-1]
        if levels[-1] == 2 or trailing >= n_required:
            action = "RETRAIN"
            reasons.append(f"{trailing} consecutive window(s) at WARNING or above; latest window {last['Status']} "
                           f"({last['Reasons']})")
        elif levels[-1] == 1:
            action = "INVESTIGATE"
            reasons.append(f"latest window WARNING ({last['Reasons']})")
    flagged = drift[(drift["Status"] == "DRIFT") & drift["Group"].isin(["model input", "target"])]
    if len(flagged):
        reasons.append("drift in " + ", ".join(flagged["Feature"]))
        if action == "NONE":
            action = "INVESTIGATE"
    elif action == "RETRAIN":
        horizon = complete.iloc[-1]["Mean_Horizon"]
        reasons.append(f"no input/target drift detected; the latest window is forecast {horizon:.0f} days ahead on average, "
                       "so part of the error may be horizon-related (recursive forecasting)")
    return {"action": action, "reasons": reasons or ["performance and inputs within thresholds"]}


# ------------------------------------------------------------------
# Charts
# ------------------------------------------------------------------

def plot_performance(windows, rolling, log, cfg, path=None):
    import matplotlib
    import matplotlib.pyplot as plt
    ref, th = cfg["reference_metrics"], cfg["thresholds"]
    colors = {"OK": "#2f80ed", "WARNING": "#f2994a", "CRITICAL": "#d64545", "INCOMPLETE": "#9aa5b1"}
    comp = windows[windows["Complete"]]
    labels = [f"{s:%m-%d}" for s in comp["Start"]]
    bar_colors = [colors[s] for s in comp["Status"]]
    known = log.dropna(subset=["Actual_Sales"])

    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    ax = axes[0, 0]
    ax.plot(known["Date"], known["Actual_Sales"] / 1e6, color="black", lw=2, label="actual")
    ax.plot(known["Date"], known["Predicted_Sales"] / 1e6, color="#2f80ed", ls="--", lw=2, label="forecast")
    ax.set(title="Actual vs forecast", ylabel="Million"); ax.legend(); ax.tick_params(axis="x", rotation=30)

    for ax, col, title in [(axes[0, 1], "RMSE", "Weekly RMSE vs reference (colour = window status)"), (axes[1, 0], "MAE", "Weekly MAE vs reference")]:
        ax.bar(labels, comp[col] / 1e3, color=bar_colors)
        ax.axhline(ref[col] / 1e3, color="black", lw=1.5, label="reference")
        ax.axhline(ref[col] * th["error_ratio_warning"] / 1e3, color="#f2994a", ls="--", label=f"warning ({th['error_ratio_warning']}x)")
        ax.axhline(ref[col] * th["error_ratio_critical"] / 1e3, color="#d64545", ls="--", label=f"critical ({th['error_ratio_critical']}x)")
        if col == "RMSE" and comp["Baseline_RMSE"].notna().all():
            ax.plot(labels, comp["Baseline_RMSE"] / 1e3, "k^", label="seasonal naive baseline")
        ax.set(title=title, ylabel="Thousand", xlabel="week starting"); ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.bar(labels, comp["MAPE_normal_%"], color=bar_colors)
    ax.axhline(ref["MAPE_normal_%"], color="black", lw=1.5, label="reference")
    ax.set(title="Weekly MAPE, normal days (no Sundays/holidays)", ylabel="%", xlabel="week starting"); ax.legend(fontsize=8)

    ax = axes[2, 0]
    ax.bar(labels, comp["Bias_%"], color=bar_colors); ax.axhline(0, color="black", lw=0.8)
    for v, c in [(th["bias_pct_warning"], "#f2994a"), (th["bias_pct_critical"], "#d64545")]:
        ax.axhline(v, color=c, ls="--"); ax.axhline(-v, color=c, ls="--")
    ax.set(title="Weekly bias (positive = under-prediction)", ylabel="% of actual sales", xlabel="week starting")

    ax = axes[2, 1]
    ax.plot(rolling.index, rolling["RMSE"] / 1e3, color="#2f80ed", label="rolling RMSE")
    ax.plot(rolling.index, rolling["MAE"] / 1e3, color="#27ae60", label="rolling MAE")
    ax.axhline(ref["RMSE"] / 1e3, color="black", ls=":", label="reference RMSE")
    ax.axhline(ref["RMSE"] * th["error_ratio_warning"] / 1e3, color="#f2994a", ls="--", label="warning level")
    ax.set(title=f"Rolling {cfg['window_days']}-day error", ylabel="Thousand"); ax.legend(fontsize=8); ax.tick_params(axis="x", rotation=30)
    for a in axes.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
    return fig


def plot_drift(report, path=None):
    import matplotlib.pyplot as plt
    colors = {"OK": "#2f80ed", "WARNING": "#f2994a", "DRIFT": "#d64545", "N/A": "#9aa5b1"}
    r = report.iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].barh(r["Feature"], r["KS"], color=[colors[s] for s in r["Status"]])
    axes[0].scatter(r["KS_p95_history"], r["Feature"], color="black", marker="|", s=250, label="95th percentile of historical windows")
    axes[0].set(title="Drift score (KS) vs normal variation"); axes[0].legend(fontsize=8, loc="upper right")
    axes[1].barh(r["Feature"], r["PSI"], color=[colors[s] for s in r["Status"]])
    axes[1].axvline(0.1, color="#f2994a", ls="--"); axes[1].axvline(0.25, color="#d64545", ls="--")
    axes[1].set(title="PSI (size of the shift, for reference only)"); axes[1].set_yticklabels([])
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
    return fig


# ------------------------------------------------------------------
# Full monitoring run
# ------------------------------------------------------------------

def run_monitoring(log_path, train_path, out_dir=None, cfg=None, write=True):
    """Evaluate the prediction log. With write=True, results, charts and a feedback entry are saved in out_dir."""
    cfg = cfg or load_config()
    log = read_log(log_path)
    train = pd.read_csv(train_path, index_col="Date", parse_dates=True).sort_index()

    windows = evaluate_log(log, cfg)
    rolling = rolling_performance(log, cfg)
    current = log.rename(columns={"Actual_Sales": "Sales"})
    drift = drift_report(train, current, cfg)
    decision = retraining_decision(windows, drift, cfg)

    result = {"windows": windows, "rolling": rolling, "drift": drift, "decision": decision, "log": log}
    if write:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        windows.to_csv(out_dir / "performance_by_window.csv", index=False)
        drift.to_csv(out_dir / "drift_report.csv", index=False)
        plot_performance(windows, rolling, log, cfg, out_dir / "performance_charts.png")
        plot_drift(drift, out_dir / "drift_chart.png")
        append_feedback(out_dir / "feedback_log.csv", decision, windows, drift, cfg["model_version"])
        export_retraining_data(train, log, out_dir / "retraining_data.csv")
    return result


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Run model monitoring on dataset/monitoring/prediction_log.csv")
    parser.add_argument("--no-fail", action="store_true", help="always exit with code 0 (used by the DVC stage)")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    out = base / "dataset" / "monitoring"
    cfg = load_config(out / "monitoring_config.json")
    res = run_monitoring(out / "prediction_log.csv", base / "dataset" / "forecasting" / "train_daily.csv", out, cfg)
    print(res["windows"][["Window", "Start", "End", "RMSE", "MAE", "Bias_%", "Status", "Reasons"]].to_string(index=False))
    print(res["drift"][["Feature", "Group", "KS", "Empirical_p", "Status"]].to_string(index=False))
    action = res["decision"]["action"]
    print("Action:", action, "-", "; ".join(res["decision"]["reasons"]))
    # exit code lets a scheduler or CI job raise the alert: 0 = NONE, 1 = INVESTIGATE, 2 = RETRAIN
    sys.exit(0 if args.no_fail else {"NONE": 0, "INVESTIGATE": 1, "RETRAIN": 2}[action])
