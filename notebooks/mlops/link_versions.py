#!/usr/bin/env python3
"""
Link the model and dataset versions to the MLflow run of the deployed model.

Writes content hashes (md5, the same hash DVC uses), the DVC pointer hashes and the git commit as tags on the run,
so every experiment result can be traced to the exact model file and data it was produced with.

Usage (from the project root):  python scripts/link_versions.py [--db mlflow.db] [--run-id RUN_ID]
Run it again whenever the model, train_daily.csv, test_daily.csv or the monitoring config change.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "dataset" / "monitoring" / "monitoring_config.json"

TRACKED_FILES = {
    "version.model.xgboost_best_model.md5": "dataset/forecasting/xgboost_best_model.joblib",
    "version.data.train_daily.md5": "dataset/forecasting/train_daily.csv",
    "version.data.test_daily.md5": "dataset/forecasting/test_daily.csv",
    "version.monitoring.config.md5": "dataset/monitoring/monitoring_config.json",
}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="mlflow.db", help="tracking database, relative to the project root")
    parser.add_argument("--run-id", default=None, help="default: the model_version in monitoring_config.json")
    args = parser.parse_args()

    run_id = args.run_id or json.loads(CONFIG.read_text())["model_version"].split(":")[-1]
    db = (ROOT / args.db).resolve()
    if not db.exists():
        raise SystemExit(f"tracking database not found: {db}")

    tags = {key: md5(ROOT / rel) for key, rel in TRACKED_FILES.items()}

    # datasets versioned by DVC: use the hash stored in each .dvc pointer file
    for pointer in sorted((ROOT / "dataset").rglob("*.dvc")):
        match = re.search(r"md5:\s*([0-9a-f]{32})", pointer.read_text())
        if match:
            tags[f"version.dvc.{pointer.name[:-4]}.md5"] = match.group(1)

    commit = git("rev-parse", "HEAD")
    if commit:
        tags["version.git.commit"] = commit
        tags["version.git.dirty"] = str(bool(git("status", "--porcelain"))).lower()

    client = MlflowClient(tracking_uri=f"sqlite:///{db.as_posix()}")
    for key, value in tags.items():
        client.set_tag(run_id, key, value)
        print(f"{key} = {value}")
    print(f"\n{len(tags)} tags written to run {run_id} in {db.name}")


if __name__ == "__main__":
    main()
