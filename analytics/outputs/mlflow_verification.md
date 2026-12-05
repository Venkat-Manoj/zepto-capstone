# Zepto Data & ML Coursework Capstone — MLflow Experiment Verification Report

- **Generated (UTC):** `2026-12-05T08:15:15.377290+00:00`
- **Tracking Store:** Local FileStore (`mlruns/`, gitignored)
- **Total Verified Runs (queried via `MlflowClient`):** `5` (`FINISHED`)

## Experiment 1: `Zepto-Titanic-Classification` (`experiment_id: 593503893324287727`, `4` runs)

| Run Name | Run ID | Status | Test F1 | Test ROC-AUC | CV Best F1 | OOB Accuracy (training estimate) |
|---|---|---|---:|---:|---:|---:|
| `Logistic_Regression` | `5dff168a3a9045a68da8443bef5a30bf` | `FINISHED` | 0.7244 | 0.8437 | — | — |
| `Decision_Tree` | `420aa8e209494c0c87123972e8818838` | `FINISHED` | 0.6557 | 0.7971 | — | — |
| `Random_Forest_Baseline` | `40fe0a7fc1a146f0bf221d1367368302` | `FINISHED` | 0.7344 | 0.8287 | — | — |
| `Random_Forest_GridSearchCV_Best` | `4935fee51fc844139ef4bd62fda665e9` | `FINISHED` | 0.7069 | 0.8465 | 0.7436 | 0.8301 |

## Experiment 2: `Zepto-Unsupervised-Clustering` (`experiment_id: 578887901753972644`, `1` run)

| Run Name | Run ID | Status | Selected `k` | Silhouette Score | PCA Cumulative Variance |
|---|---|---|---:|---:|---:|
| `PCA_KMeans_k6` | `67308c917f0c45978cbf5c498ef846ed` | `FINISHED` | 6 | 0.3852 | 0.9280 |

## Opening MLflow UI

```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"
python -m mlflow ui --backend-store-uri ./mlruns --port 5000
```

> **Windows Host Note:** On this specific Windows machine, launching `mlflow ui` was blocked by Windows Application Control on `sqlalchemy/util/_collections_cy.cp313-win_amd64.pyd`. Tracking and programmatic verification via `MlflowClient` + FileStore succeeded without error.
