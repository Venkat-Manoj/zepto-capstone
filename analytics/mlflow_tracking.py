"""Reproducible local MLflow tracking for Zepto Titanic classification and PCA + K-Means clustering."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ANALYTICS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYTICS_DIR.parent
OUT_DIR = ANALYTICS_DIR / "outputs"
if str(ANALYTICS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYTICS_DIR))

from unsupervised import (
    CATEGORICAL_FEATURES,
    DEFAULT_CSV as BOOKS_CSV,
    NUMERIC_FEATURES,
    build_feature_preprocessor,
    compute_sha256,
    evaluate_kmeans_candidates,
    load_and_validate_catalogue,
    run_unsupervised_pipeline,
    select_pca_components,
)

TITANIC_CSV = ANALYTICS_DIR / "titanic.csv"
DEFAULT_TRACKING_DIR = REPO_ROOT / "mlruns"
DEFAULT_ARTIFACT_DIR = REPO_ROOT / "mlartifacts"

EXP_TITANIC = "Zepto-Titanic-Classification"
EXP_UNSUPERVISED = "Zepto-Unsupervised-Clustering"


def _load_modeling_module():
    spec = importlib.util.spec_from_file_location("zepto_modeling_02", ANALYTICS_DIR / "02_modeling.py")
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load analytics/02_modeling.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_tracking_uri(tracking_dir: Path = DEFAULT_TRACKING_DIR) -> str:
    """Return local FileStore MLflow tracking URI."""
    tracking_dir.mkdir(parents=True, exist_ok=True)
    return tracking_dir.resolve().as_uri()


def _ensure_experiment(client: MlflowClient, name: str, artifact_dir: Path) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return client.create_experiment(name=name, artifact_location=artifact_dir.resolve().as_uri())


def track_titanic_experiments(
    client: MlflowClient,
    *,
    titanic_csv: Path = TITANIC_CSV,
    out_dir: Path = OUT_DIR,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Track Logistic Regression, Decision Tree, Random Forest, and GridSearchCV Best Estimator."""
    if not titanic_csv.exists():
        raise FileNotFoundError(f"Titanic CSV not found at {titanic_csv}")

    modeling = _load_modeling_module()
    df = pd.read_csv(titanic_csv)
    dataset_sha256 = compute_sha256(titanic_csv)

    feature_cols = [c for c in df.columns if c not in modeling.CLASSIFICATION_EXCLUDE]
    X = df[feature_cols].copy()
    y = df["survived"].astype(int)
    numeric_cols = [c for c in modeling.CLASSIFICATION_NUMERIC if c in X.columns]
    cat_cols = [c for c in modeling.CLASSIFICATION_CATEGORICAL if c in X.columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    exp_id = _ensure_experiment(client, EXP_TITANIC, artifact_dir)
    mlflow.set_experiment(EXP_TITANIC)

    baseline_specs = [
        (
            "Logistic_Regression",
            Pipeline([
                ("preprocess", modeling.make_classifier_preprocessor(numeric_cols, cat_cols)),
                ("model", LogisticRegression(max_iter=2000, random_state=seed)),
            ]),
            {"model_family": "LogisticRegression", "max_iter": 2000},
        ),
        (
            "Decision_Tree",
            Pipeline([
                ("preprocess", modeling.make_classifier_preprocessor(numeric_cols, cat_cols)),
                ("model", DecisionTreeClassifier(max_depth=5, random_state=seed)),
            ]),
            {"model_family": "DecisionTreeClassifier", "max_depth": 5},
        ),
        (
            "Random_Forest_Baseline",
            Pipeline([
                ("preprocess", modeling.make_classifier_preprocessor(numeric_cols, cat_cols)),
                ("model", RandomForestClassifier(n_estimators=300, random_state=seed)),
            ]),
            {"model_family": "RandomForestClassifier", "n_estimators": 300},
        ),
    ]

    for run_name, pipe, extra_params in baseline_specs:
        with mlflow.start_run(run_name=run_name):
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            duration = round(time.perf_counter() - t0, 4)
            metrics, _, _ = modeling.evaluate_classifier(run_name, pipe, X_test, y_test)
            mlflow.set_tags({"dataset_name": titanic_csv.name, "dataset_sha256": dataset_sha256})
            mlflow.log_params({
                "dataset_name": titanic_csv.name,
                "dataset_sha256_prefix": dataset_sha256[:16],
                "split_strategy": "stratified_80_20",
                "seed": seed,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                **extra_params,
            })
            mlflow.log_metrics({
                "test_accuracy": round(float(metrics["accuracy"]), 4),
                "test_precision": round(float(metrics["precision"]), 4),
                "test_recall": round(float(metrics["recall"]), 4),
                "test_f1": round(float(metrics["f1"]), 4),
                "test_roc_auc": round(float(metrics["auc"]), 4),
                "training_seconds": duration,
            })
            mlflow.sklearn.log_model(
                pipe,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}"],
            )
            for artifact in ["classifier_metrics.csv", "modeling_report.md", "roc_curves.png"]:
                fpath = out_dir / artifact
                if fpath.exists():
                    mlflow.log_artifact(str(fpath), artifact_path="reports")

    # 4. GridSearchCV Best Estimator (2 x 3 x 2 = 12 candidates, 5-fold CV, F1 scoring, oob_score=True)
    with mlflow.start_run(run_name="Random_Forest_GridSearchCV_Best"):
        t0 = time.perf_counter()
        rf_pipe = Pipeline([
            ("preprocess", modeling.make_classifier_preprocessor(numeric_cols, cat_cols)),
            ("model", RandomForestClassifier(oob_score=True, random_state=seed, n_jobs=1)),
        ])
        grid = GridSearchCV(
            rf_pipe,
            param_grid={
                "model__n_estimators": [200, 300],
                "model__max_depth": [None, 5, 10],
                "model__max_features": ["sqrt", "log2"],
            },
            scoring="f1",
            cv=5,
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        duration = round(time.perf_counter() - t0, 4)

        best_rf = grid.best_estimator_
        pred = best_rf.predict(X_test)
        proba = best_rf.predict_proba(X_test)[:, 1]
        best_oob = float(best_rf.named_steps["model"].oob_score_)

        mlflow.set_tags({"dataset_name": titanic_csv.name, "dataset_sha256": dataset_sha256})
        mlflow.log_params({
            "dataset_name": titanic_csv.name,
            "dataset_sha256_prefix": dataset_sha256[:16],
            "model_family": "GridSearchCV_RandomForestClassifier",
            "cv_folds": 5,
            "cv_scoring": "f1",
            "param_combinations": 12,
            "oob_score_enabled": True,
            "seed": seed,
            **{f"best_{k}": v for k, v in grid.best_params_.items()},
        })
        mlflow.log_metrics({
            "cv_best_f1": round(float(grid.best_score_), 4),
            "oob_score": round(best_oob, 4),
            "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "test_precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "training_seconds": duration,
        })
        mlflow.sklearn.log_model(
            best_rf,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}"],
        )
        for artifact in ["best_classifier_pipeline.joblib", "modeling_report.md"]:
            fpath = out_dir / artifact
            if fpath.exists():
                mlflow.log_artifact(str(fpath), artifact_path="reports")

    runs = client.search_runs(experiment_ids=[exp_id], order_by=["attributes.start_time ASC"])
    return {
        "experiment_name": EXP_TITANIC,
        "experiment_id": exp_id,
        "run_count": len(runs),
        "runs": [
            {
                "run_id": r.info.run_id,
                "run_name": r.info.run_name,
                "status": r.info.status,
                "test_f1": r.data.metrics.get("test_f1"),
                "test_roc_auc": r.data.metrics.get("test_roc_auc"),
                "cv_best_f1": r.data.metrics.get("cv_best_f1"),
                "oob_score": r.data.metrics.get("oob_score"),
            }
            for r in runs
        ],
    }


def track_unsupervised_experiment(
    client: MlflowClient,
    *,
    books_csv: Path = BOOKS_CSV,
    out_dir: Path = OUT_DIR,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Track exploratory PCA + K-Means clustering on the scraped book catalogue."""
    exp_id = _ensure_experiment(client, EXP_UNSUPERVISED, artifact_dir)
    mlflow.set_experiment(EXP_UNSUPERVISED)

    t0 = time.perf_counter()
    report = run_unsupervised_pipeline(csv_path=books_csv, out_dir=out_dir, seed=seed, save_outputs=True)

    df, _ = load_and_validate_catalogue(books_csv)
    pre = build_feature_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_enc = pre.fit_transform(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    pca_model, X_pca, _ = select_pca_components(X_enc, variance_threshold=0.90, seed=seed)
    _, fitted_models, best_k = evaluate_kmeans_candidates(X_pca, k_min=2, k_max=8, n_init=20, seed=seed)
    duration = round(time.perf_counter() - t0, 4)

    with mlflow.start_run(run_name=f"PCA_KMeans_k{best_k}"):
        mlflow.set_tags({
            "dataset_name": books_csv.name,
            "dataset_sha256": report["dataset_sha256"],
            "experiment_scope": "exploratory_clustering_demo_catalogue",
        })
        mlflow.log_params({
            "dataset_name": books_csv.name,
            "dataset_sha256_prefix": report["dataset_sha256"][:16],
            "row_count": report["validation"]["row_count"],
            "numeric_features": ",".join(NUMERIC_FEATURES),
            "categorical_features": ",".join(CATEGORICAL_FEATURES),
            "pca_n_components": report["pca"]["n_components_retained"],
            "pca_variance_target": report["pca"]["variance_threshold_target"],
            "selected_k": best_k,
            "n_init": 20,
            "seed": seed,
        })
        for cand in report["kmeans_selection"]["candidates"]:
            step = int(cand["k"])
            mlflow.log_metrics(
                {
                    "candidate_silhouette": float(cand["silhouette_score"]),
                    "candidate_inertia": float(cand["inertia"]),
                },
                step=step,
            )
        mlflow.log_metrics({
            "pca_cumulative_variance": float(report["pca"]["retained_cumulative_variance"]),
            "selected_silhouette_score": float(report["kmeans_selection"]["selected_silhouette_score"]),
            "selected_inertia": float(report["kmeans_selection"]["selected_inertia"]),
            "selected_calinski_harabasz": float(report["kmeans_selection"]["selected_calinski_harabasz"]),
            "selected_davies_bouldin": float(report["kmeans_selection"]["selected_davies_bouldin"]),
            "duration_seconds": duration,
        })
        mlflow.sklearn.log_model(
            pca_model,
            name="pca_model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}"],
        )
        mlflow.sklearn.log_model(
            fitted_models[best_k],
            name="kmeans_model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            pip_requirements=[f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}"],
        )
        for artifact in [
            "unsupervised_report.json",
            "unsupervised_report.md",
            "kmeans_metrics.csv",
            "clustered_catalogue.csv",
            "cluster_profile_report.md",
            "pca_explained_variance.png",
            "kmeans_clusters.png",
            "cluster_profiles.png",
        ]:
            fpath = out_dir / artifact
            if fpath.exists():
                mlflow.log_artifact(str(fpath), artifact_path="reports")

    runs = client.search_runs(experiment_ids=[exp_id], order_by=["attributes.start_time ASC"])
    return {
        "experiment_name": EXP_UNSUPERVISED,
        "experiment_id": exp_id,
        "run_count": len(runs),
        "runs": [
            {
                "run_id": r.info.run_id,
                "run_name": r.info.run_name,
                "status": r.info.status,
                "selected_k": r.data.params.get("selected_k"),
                "selected_silhouette_score": r.data.metrics.get("selected_silhouette_score"),
                "pca_cumulative_variance": r.data.metrics.get("pca_cumulative_variance"),
            }
            for r in runs
        ],
    }


def run_zepto_mlflow_tracking(
    *,
    tracking_dir: Path = DEFAULT_TRACKING_DIR,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    out_dir: Path = OUT_DIR,
    tracking_uri: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run and verify all Zepto MLflow experiments."""
    resolved_uri = tracking_uri or get_tracking_uri(tracking_dir)
    mlflow.set_tracking_uri(resolved_uri)
    client = MlflowClient(tracking_uri=resolved_uri)

    titanic_summary = track_titanic_experiments(
        client, out_dir=out_dir, artifact_dir=artifact_dir, seed=seed
    )
    unsup_summary = track_unsupervised_experiment(
        client, out_dir=out_dir, artifact_dir=artifact_dir, seed=seed
    )

    verification = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "tracking_uri": resolved_uri,
        "experiments": [titanic_summary, unsup_summary],
        "total_verified_runs": titanic_summary["run_count"] + unsup_summary["run_count"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mlflow_verification.json").write_text(
        json.dumps(verification, indent=2), encoding="utf-8"
    )
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description="Log Zepto Titanic and Unsupervised runs to local MLflow.")
    parser.add_argument("--tracking-dir", type=Path, default=DEFAULT_TRACKING_DIR)
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = run_zepto_mlflow_tracking(
        tracking_dir=args.tracking_dir, tracking_uri=args.tracking_uri, seed=args.seed
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
