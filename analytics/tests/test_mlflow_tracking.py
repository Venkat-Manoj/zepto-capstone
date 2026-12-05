"""Tests for Zepto local MLflow tracking integration."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import mlflow
from mlflow.tracking import MlflowClient

ANALYTICS_DIR = Path(__file__).resolve().parents[1]
if str(ANALYTICS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYTICS_DIR))

from mlflow_tracking import EXP_TITANIC, EXP_UNSUPERVISED, run_zepto_mlflow_tracking


def test_zepto_mlflow_tracking_logs_verified_runs(tmp_path):
    tracking_dir = tmp_path / "mlruns"
    artifact_dir = tmp_path / "mlartifacts"
    out_dir = tmp_path / "outputs"

    summary = run_zepto_mlflow_tracking(
        tracking_dir=tracking_dir,
        artifact_dir=artifact_dir,
        out_dir=out_dir,
        seed=42,
    )
    assert summary["total_verified_runs"] == 5
    exp_names = {e["experiment_name"] for e in summary["experiments"]}
    assert exp_names == {EXP_TITANIC, EXP_UNSUPERVISED}

    client = MlflowClient(tracking_uri=summary["tracking_uri"])
    titanic_exp = client.get_experiment_by_name(EXP_TITANIC)
    unsup_exp = client.get_experiment_by_name(EXP_UNSUPERVISED)
    assert titanic_exp is not None and unsup_exp is not None
    assert len(client.search_runs([titanic_exp.experiment_id])) == 4
    assert len(client.search_runs([unsup_exp.experiment_id])) == 1
    assert (out_dir / "mlflow_verification.json").exists()
