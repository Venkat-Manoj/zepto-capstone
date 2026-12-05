from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


ANALYTICS = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("zepto_modeling", ANALYTICS / "02_modeling.py")
assert SPEC is not None and SPEC.loader is not None
modeling = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(modeling)


def test_classifier_accuracy_is_fraction_of_correct_test_predictions():
    class FixedClassifier:
        def predict(self, X):
            return np.array([0, 1, 1, 1])

        def predict_proba(self, X):
            return np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9]])

    metrics, predictions, _ = modeling.evaluate_classifier(
        "fixed",
        FixedClassifier(),
        pd.DataFrame({"feature": [1, 2, 3, 4]}),
        pd.Series([0, 0, 1, 1]),
    )
    assert metrics["accuracy"] == 0.75
    assert metrics["accuracy"] == float(np.mean(predictions == np.array([0, 0, 1, 1])))
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_committed_coursework_metrics_and_oob_estimate_are_in_range():
    classifier_metrics = pd.read_csv(ANALYTICS / "outputs" / "classifier_metrics.csv")
    for column in ("accuracy", "precision", "recall", "f1", "auc"):
        assert classifier_metrics[column].between(0.0, 1.0).all()

    report = json.loads((ANALYTICS / "outputs" / "mlflow_verification.json").read_text(encoding="utf-8"))
    titanic = next(item for item in report["experiments"] if item["experiment_name"] == "Zepto-Titanic-Classification")
    tracked_oob = [run["oob_score"] for run in titanic["runs"] if run.get("oob_score") is not None]
    assert tracked_oob == [0.8301]
    assert all(0.0 <= value <= 1.0 for value in tracked_oob)
