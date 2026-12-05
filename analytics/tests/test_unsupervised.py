"""Unit and integration tests for Zepto exploratory PCA + K-Means clustering."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ANALYTICS_DIR = Path(__file__).resolve().parents[1]
if str(ANALYTICS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYTICS_DIR))

from unsupervised import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_feature_preprocessor,
    evaluate_kmeans_candidates,
    load_and_validate_catalogue,
    run_unsupervised_pipeline,
    select_pca_components,
)


def _sample_catalogue(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    categories = ["Mystery", "Historical Fiction", "Travel"]
    prices_gbp = np.round(rng.uniform(10.0, 60.0, size=n), 2)
    return pd.DataFrame({
        "title": [f"Book {i}" for i in range(n)],
        "price_gbp": prices_gbp,
        "price_inr": np.round(prices_gbp * 105.50, 2),
        "rating": rng.integers(1, 6, size=n),
        "in_stock": [True] * n,
        "category": [categories[i % 3] for i in range(n)],
    })


def test_load_and_validate_catalogue_checks_missing_file_and_columns(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_and_validate_catalogue(tmp_path / "missing.csv")

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"title": ["A"], "price_gbp": [10.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Missing required columns" if False else "missing required columns"):
        load_and_validate_catalogue(bad_csv)


def test_pca_explained_variance_and_kmeans_bounds(tmp_path):
    df = _sample_catalogue(24)
    pre = build_feature_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_enc = pre.fit_transform(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])

    pca_model, X_pca, pca_summary = select_pca_components(X_enc, variance_threshold=0.90, seed=42)
    assert pca_summary["retained_cumulative_variance"] >= 0.90
    assert X_pca.shape == (24, pca_model.n_components_)
    assert len(pca_summary["full_explained_variance_ratio"]) == X_enc.shape[1]

    # Sample-size bound: with 7 samples, k_max=8 must cap at n-1=6.
    metrics_df, _, best_k = evaluate_kmeans_candidates(X_pca[:7], k_min=2, k_max=8, n_init=5, seed=42)
    assert metrics_df["k"].max() == 6
    assert 2 <= best_k <= 6


def test_unsupervised_pipeline_reproducible_and_creates_outputs(tmp_path):
    csv_path = tmp_path / "cleaned_books.csv"
    _sample_catalogue(36).to_csv(csv_path, index=False)
    out_dir = tmp_path / "outputs"

    r1 = run_unsupervised_pipeline(csv_path=csv_path, out_dir=out_dir, seed=42, save_outputs=True)
    r2 = run_unsupervised_pipeline(csv_path=csv_path, out_dir=out_dir, seed=42, save_outputs=False)

    assert r1["kmeans_selection"]["selected_k"] == r2["kmeans_selection"]["selected_k"]
    assert r1["kmeans_selection"]["selected_silhouette_score"] == r2["kmeans_selection"]["selected_silhouette_score"]

    expected_files = [
        "unsupervised_report.json",
        "unsupervised_report.md",
        "kmeans_metrics.csv",
        "clustered_catalogue.csv",
        "cluster_profile_report.md",
        "pca_explained_variance.png",
        "kmeans_clusters.png",
        "cluster_profiles.png",
    ]
    for name in expected_files:
        assert (out_dir / name).exists(), f"Missing output artifact: {name}"
