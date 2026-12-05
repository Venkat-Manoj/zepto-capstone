"""Exploratory PCA + K-Means clustering on the scraped Zepto (Books to Scrape) catalogue."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
DEFAULT_CSV = REPO_ROOT / "data_pipeline" / "outputs" / "cleaned_books.csv"
OUT_DIR = ROOT / "outputs"

REQUIRED_COLUMNS = ["title", "price_gbp", "price_inr", "rating", "in_stock", "category"]
NUMERIC_FEATURES = ["price_inr", "rating"]
CATEGORICAL_FEATURES = ["category"]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 digest of a dataset file for reproducibility tracking."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_validate_catalogue(csv_path: Path = DEFAULT_CSV) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the scraped catalogue CSV and validate schema, types, and missingness."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Cleaned catalogue CSV not found at {csv_path}. "
            "Run `python data_pipeline/pipeline.py` first to generate the real scraped catalogue."
        )

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Catalogue CSV is missing required columns: {missing_cols}")

    if len(df) < 10:
        raise ValueError(f"Catalogue has too few rows ({len(df)}) for meaningful PCA + K-Means clustering.")

    df = df.copy()
    for num_col in ["price_gbp", "price_inr", "rating"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df["in_stock"] = df["in_stock"].astype(bool)
    df["title"] = df["title"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    null_counts = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}
    # Drop rows only if identity fields are missing; numeric fields are median-imputed inside pipeline.
    df = df[df["title"].ne("") & df["category"].ne("")].reset_index(drop=True)

    validation_summary = {
        "row_count": int(len(df)),
        "columns": list(df.columns),
        "null_counts": null_counts,
        "unique_titles": int(df["title"].nunique()),
        "unique_categories": int(df["category"].nunique()),
        "category_counts": {str(k): int(v) for k, v in df["category"].value_counts().items()},
        "in_stock_true_count": int(df["in_stock"].sum()),
        "excluded_features_rationale": {
            "title": "Unique item identifier; high-cardinality free text excluded from distance geometry.",
            "price_gbp": "Exact linear multiple of price_inr (1 GBP = 105.50 INR); excluded to avoid double-weighting price.",
            "in_stock": "Zero-variance constant column (True for all records in this scrape).",
        },
    }
    return df, validation_summary


def build_feature_preprocessor(
    numeric_cols: list[str] = NUMERIC_FEATURES,
    categorical_cols: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create preprocessing pipeline: median imputation + scaling for numeric, most_frequent + OHE for categorical."""
    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )


def select_pca_components(
    X_encoded: np.ndarray,
    *,
    variance_threshold: float = 0.90,
    seed: int = 42,
) -> tuple[PCA, np.ndarray, dict[str, Any]]:
    """Fit full PCA for diagnostics, then retain minimum components meeting cumulative variance threshold."""
    if not (0.0 < variance_threshold <= 1.0):
        raise ValueError(f"variance_threshold must be in (0, 1], got {variance_threshold}")

    full_pca = PCA(random_state=seed)
    full_pca.fit(X_encoded)

    explained = full_pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    n_retained = int(np.searchsorted(cumulative, variance_threshold) + 1)
    n_retained = max(2, min(n_retained, X_encoded.shape[1]))

    retained_pca = PCA(n_components=n_retained, random_state=seed)
    X_pca = retained_pca.fit_transform(X_encoded)

    pca_summary = {
        "n_input_features": int(X_encoded.shape[1]),
        "variance_threshold_target": variance_threshold,
        "n_components_retained": n_retained,
        "full_explained_variance_ratio": [round(float(v), 4) for v in explained],
        "full_cumulative_variance": [round(float(v), 4) for v in cumulative],
        "retained_cumulative_variance": round(float(cumulative[n_retained - 1]), 4),
    }
    return retained_pca, X_pca, pca_summary


def evaluate_kmeans_candidates(
    X_pca: np.ndarray,
    *,
    k_min: int = 2,
    k_max: int = 8,
    n_init: int = 20,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[int, KMeans], int]:
    """Evaluate K-Means across candidate k values subject to sample-size constraints."""
    n_samples = len(X_pca)
    effective_k_max = min(k_max, n_samples - 1)
    if effective_k_max < k_min:
        raise ValueError(f"Not enough samples ({n_samples}) to evaluate k >= {k_min}.")

    rows: list[dict[str, Any]] = []
    fitted_models: dict[int, KMeans] = {}
    for k in range(k_min, effective_k_max + 1):
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
        labels = km.fit_predict(X_pca)
        sil = float(silhouette_score(X_pca, labels))
        ch = float(calinski_harabasz_score(X_pca, labels))
        db = float(davies_bouldin_score(X_pca, labels))
        rows.append(
            {
                "k": k,
                "silhouette_score": round(sil, 4),
                "inertia": round(float(km.inertia_), 4),
                "calinski_harabasz": round(ch, 4),
                "davies_bouldin": round(db, 4),
            }
        )
        fitted_models[k] = km

    metrics_df = pd.DataFrame(rows)
    best_row = metrics_df.sort_values(
        ["silhouette_score", "calinski_harabasz", "k"],
        ascending=[False, False, True],
    ).iloc[0]
    best_k = int(best_row["k"])
    return metrics_df, fitted_models, best_k


def build_cluster_profiles(clustered_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Summarize each cluster using interpretable original catalogue features."""
    profiles: list[dict[str, Any]] = []
    total = len(clustered_df)
    for cluster_id, group in clustered_df.groupby("cluster"):
        cat_counts = {str(k): int(v) for k, v in group["category"].value_counts().items()}
        dominant_cat = max(cat_counts.items(), key=lambda kv: kv[1])[0]
        dominant_pct = round(100.0 * cat_counts[dominant_cat] / len(group), 2)
        profiles.append(
            {
                "cluster": int(cluster_id),
                "size": int(len(group)),
                "share_pct": round(100.0 * len(group) / total, 2),
                "avg_price_gbp": round(float(group["price_gbp"].mean()), 2),
                "median_price_gbp": round(float(group["price_gbp"].median()), 2),
                "avg_price_inr": round(float(group["price_inr"].mean()), 2),
                "median_price_inr": round(float(group["price_inr"].median()), 2),
                "min_price_inr": round(float(group["price_inr"].min()), 2),
                "max_price_inr": round(float(group["price_inr"].max()), 2),
                "avg_rating": round(float(group["rating"].mean()), 2),
                "median_rating": round(float(group["rating"].median()), 2),
                "dominant_category": dominant_cat,
                "dominant_category_pct": dominant_pct,
                "category_composition": cat_counts,
                "sample_titles": group["title"].head(3).tolist(),
            }
        )
    return profiles


def plot_pca_variance(pca_summary: dict[str, Any], out_path: Path) -> None:
    """Save scree and cumulative explained variance chart."""
    ratios = pca_summary["full_explained_variance_ratio"]
    cum = pca_summary["full_cumulative_variance"]
    comps = [f"PC{i + 1}" for i in range(len(ratios))]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(comps, ratios, alpha=0.75, label="Individual Explained Variance")
    ax.plot(comps, cum, marker="o", color="#d97706", linewidth=2, label="Cumulative Explained Variance")
    ax.axhline(
        pca_summary["variance_threshold_target"],
        color="#dc2626",
        linestyle="--",
        linewidth=1.2,
        label=f"{int(pca_summary['variance_threshold_target'] * 100)}% Variance Target",
    )
    for idx, val in enumerate(cum):
        ax.text(idx, val + 0.025, f"{val * 100:.1f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("Zepto Catalogue PCA — Explained Variance by Component")
    ax.legend(loc="center right")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_kmeans_diagnostics_and_clusters(
    metrics_df: pd.DataFrame,
    X_pca: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    best_k: int,
    out_path: Path,
) -> None:
    """Save 2-panel visualization: silhouette/elbow curves and PC1-vs-PC2 cluster scatter."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    ax1.plot(metrics_df["k"], metrics_df["silhouette_score"], marker="o", color="#2563eb", label="Silhouette Score")
    ax1.axvline(best_k, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Selected k={best_k}")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Silhouette Score", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.set_xticks(metrics_df["k"])
    ax1.set_title("K-Means Model Selection (k=2..8)")
    ax1.grid(alpha=0.25)

    ax1_twin = ax1.twinx()
    ax1_twin.plot(metrics_df["k"], metrics_df["inertia"], marker="s", linestyle=":", color="#059669", label="Inertia")
    ax1_twin.set_ylabel("Inertia (WCSS)", color="#059669")
    ax1_twin.tick_params(axis="y", labelcolor="#059669")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    scatter = ax2.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels,
        cmap="tab10",
        s=55,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.4,
    )
    ax2.scatter(
        centers[:, 0],
        centers[:, 1],
        c="black",
        marker="X",
        s=160,
        label="Cluster Centroids",
    )
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_title(f"Exploratory K-Means Clusters in PCA Space (k={best_k})")
    ax2.legend(loc="best")
    ax2.grid(alpha=0.25)
    fig.colorbar(scatter, ax=ax2, label="Cluster ID")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_profiles(clustered_df: pd.DataFrame, out_path: Path) -> None:
    """Save cluster profile comparison across price, rating, and category mix."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    clusters = sorted(clustered_df["cluster"].unique())
    price_groups = [clustered_df.loc[clustered_df["cluster"] == c, "price_inr"].values for c in clusters]
    axes[0].boxplot(price_groups, tick_labels=[f"C{c}" for c in clusters])
    axes[0].set_title("Price (INR) by Cluster")
    axes[0].set_ylabel("Price (INR)")
    axes[0].grid(axis="y", alpha=0.25)

    rating_means = clustered_df.groupby("cluster")["rating"].mean().reindex(clusters)
    axes[1].bar([f"C{c}" for c in clusters], rating_means.values, color="#0ea5e9", alpha=0.85)
    axes[1].set_ylim(0, 5.5)
    axes[1].set_title("Average Rating by Cluster")
    axes[1].set_ylabel("Mean Star Rating (1-5)")
    axes[1].grid(axis="y", alpha=0.25)

    ctab = pd.crosstab(clustered_df["cluster"], clustered_df["category"]).reindex(clusters)
    ctab.plot(kind="bar", stacked=True, ax=axes[2], colormap="Set2")
    axes[2].set_title("Category Composition by Cluster")
    axes[2].set_xlabel("Cluster")
    axes[2].set_ylabel("Book Count")
    axes[2].legend(title="Category", fontsize=8)
    axes[2].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_unsupervised_pipeline(
    csv_path: Path = DEFAULT_CSV,
    out_dir: Path = OUT_DIR,
    *,
    variance_threshold: float = 0.90,
    k_min: int = 2,
    k_max: int = 8,
    n_init: int = 20,
    seed: int = 42,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end PCA + K-Means exploratory clustering pipeline on the scraped catalogue."""
    df, validation_summary = load_and_validate_catalogue(csv_path)
    dataset_sha256 = compute_sha256(csv_path)

    preprocessor = build_feature_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_encoded = preprocessor.fit_transform(df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    encoded_feature_names = list(preprocessor.get_feature_names_out())

    pca_model, X_pca, pca_summary = select_pca_components(
        X_encoded, variance_threshold=variance_threshold, seed=seed
    )
    metrics_df, fitted_models, best_k = evaluate_kmeans_candidates(
        X_pca, k_min=k_min, k_max=k_max, n_init=n_init, seed=seed
    )
    best_km = fitted_models[best_k]

    clustered_df = df.copy()
    for idx in range(X_pca.shape[1]):
        clustered_df[f"pc_{idx + 1}"] = np.round(X_pca[:, idx], 4)
    clustered_df["cluster"] = best_km.labels_.astype(int)

    profiles = build_cluster_profiles(clustered_df)
    best_metrics = metrics_df.loc[metrics_df["k"] == best_k].iloc[0].to_dict()

    loadings = {
        f"PC{i + 1}": {
            feat: round(float(val), 4)
            for feat, val in zip(encoded_feature_names, pca_model.components_[i])
        }
        for i in range(pca_model.n_components_)
    }

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_scope": "Exploratory clustering on Books to Scrape demo catalogue (NOT real-market commercial segmentation).",
        "dataset": str(csv_path.relative_to(REPO_ROOT)) if csv_path.is_relative_to(REPO_ROOT) else str(csv_path),
        "dataset_sha256": dataset_sha256,
        "seed": seed,
        "validation": validation_summary,
        "selected_features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "encoded_features": encoded_feature_names,
        },
        "pca": {**pca_summary, "component_loadings": loadings},
        "kmeans_selection": {
            "k_range": [int(metrics_df["k"].min()), int(metrics_df["k"].max())],
            "n_init": n_init,
            "selected_k": best_k,
            "selected_silhouette_score": float(best_metrics["silhouette_score"]),
            "selected_inertia": float(best_metrics["inertia"]),
            "selected_calinski_harabasz": float(best_metrics["calinski_harabasz"]),
            "selected_davies_bouldin": float(best_metrics["davies_bouldin"]),
            "candidates": metrics_df.to_dict(orient="records"),
        },
        "cluster_profiles": profiles,
    }

    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "unsupervised_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        metrics_df.to_csv(out_dir / "kmeans_metrics.csv", index=False)
        clustered_df.to_csv(out_dir / "clustered_catalogue.csv", index=False)

        plot_pca_variance(pca_summary, out_dir / "pca_explained_variance.png")
        plot_kmeans_diagnostics_and_clusters(
            metrics_df,
            X_pca,
            best_km.labels_,
            best_km.cluster_centers_,
            best_k,
            out_dir / "kmeans_clusters.png",
        )
        plot_cluster_profiles(clustered_df, out_dir / "cluster_profiles.png")

        profile_md_lines = [
            "# Zepto Catalogue — Cluster Profile Report",
            "",
            "> **Exploratory Scope Notice:** Source records come from Books to Scrape (`cleaned_books.csv`), a synthetic demo bookstore with randomly assigned prices and ratings. Clusters reflect geometric groupings in that demo sample rather than real commercial demand or validated customer segments.",
            "",
            "| Cluster | Size | Share (%) | Avg Price (INR) | Median Price (INR) | Avg Price (GBP) | Avg Rating | Dominant Category |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for p in profiles:
            profile_md_lines.append(
                f"| C{p['cluster']} | {p['size']} | {p['share_pct']:.1f}% | "
                f"{p['avg_price_inr']:.2f} | {p['median_price_inr']:.2f} | {p['avg_price_gbp']:.2f} | "
                f"{p['avg_rating']:.2f} | {p['dominant_category']} ({p['dominant_category_pct']:.1f}%) |"
            )
        profile_md_lines.extend(["", "## Category Composition & Sample Titles", ""])
        for p in profiles:
            comp_str = ", ".join(f"{k}: {v}" for k, v in p["category_composition"].items())
            samples_str = "; ".join(p["sample_titles"])
            profile_md_lines.append(
                f"- **Cluster {p['cluster']} (`n={p['size']}`):** Categories: `{comp_str}`. Examples: *{samples_str}*."
            )
        (out_dir / "cluster_profile_report.md").write_text(
            "\n".join(profile_md_lines) + "\n", encoding="utf-8"
        )

        report_md_lines = [
            "# Zepto Data & ML Coursework Capstone — Exploratory PCA + K-Means Clustering Report",
            "",
            f"- **Generated (UTC):** {report['generated_at_utc']}",
            f"- **Dataset:** `{report['dataset']}` (`{validation_summary['row_count']}` records, SHA-256: `{dataset_sha256[:16]}...`)",
            f"- **Scope Warning:** {report['experiment_scope']}",
            "",
            "## 1. Feature Selection & Preprocessing",
            "",
            f"- **Selected features:** `{NUMERIC_FEATURES}` (median-imputed + `StandardScaler`) and `{CATEGORICAL_FEATURES}` (most-frequent-imputed + `OneHotEncoder`).",
            "- **Excluded columns:**",
            "  - `title`: unique identifier per book.",
            "  - `price_gbp`: exact linear multiple of `price_inr` (`1 GBP = 105.50 INR`).",
            "  - `in_stock`: zero-variance column (`True` for all 69 books).",
            f"- **Missing values observed:** `{validation_summary['null_counts']}`",
            "",
            "## 2. PCA Dimensionality Reduction",
            "",
            f"- **Input encoded dimensions:** `{pca_summary['n_input_features']}`",
            f"- **Dimensions retained (>= {int(variance_threshold * 100)}% target):** `{pca_summary['n_components_retained']}`",
            f"- **Cumulative variance retained:** `{pca_summary['retained_cumulative_variance'] * 100:.2f}%`",
            f"- **Per-component explained variance:** `{pca_summary['full_explained_variance_ratio']}`",
            "",
            "## 3. K-Means Model Selection (k=2..8, n_init=20, seed=42)",
            "",
            "| k | Silhouette Score | Inertia (WCSS) | Calinski-Harabasz | Davies-Bouldin |",
            "|---:|---:|---:|---:|---:|",
        ]
        for row in report["kmeans_selection"]["candidates"]:
            report_md_lines.append(
                f"| {row['k']} | {row['silhouette_score']:.4f} | {row['inertia']:.4f} | "
                f"{row['calinski_harabasz']:.4f} | {row['davies_bouldin']:.4f} |"
            )
        report_md_lines.extend([
            "",
            f"**Selected `k = {best_k}`** (highest silhouette score `{best_metrics['silhouette_score']:.4f}` across `k=2..8`).",
            "",
            "## 4. Cluster Profiles",
            "",
            *profile_md_lines[4:],
            "",
            "## 5. Practical Interpretation & Limitations",
            "",
            "- Silhouette scores across `k=2..8` peak at a modest value (`{:.4f}`), reflecting weak-to-moderate separation because Books to Scrape assigns prices and ratings randomly within categories.".format(best_metrics["silhouette_score"]),
            "- With only 69 scraped books across 3 categories (`Mystery`: 32, `Historical Fiction`: 26, `Travel`: 11), finer clusters represent exploratory price/rating/category bands rather than statistically stable market segments.",
            "- Treated strictly as exploratory catalogue profiling; not a commercial pricing or merchandising recommendation.",
        ])
        (out_dir / "unsupervised_report.md").write_text(
            "\n".join(report_md_lines) + "\n", encoding="utf-8"
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exploratory PCA + K-Means clustering on cleaned_books.csv.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--variance-threshold", type=float, default=0.90)
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--n-init", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = run_unsupervised_pipeline(
        csv_path=args.csv,
        out_dir=args.out_dir,
        variance_threshold=args.variance_threshold,
        k_min=args.k_min,
        k_max=args.k_max,
        n_init=args.n_init,
        seed=args.seed,
    )
    print(json.dumps(out["kmeans_selection"], indent=2))


if __name__ == "__main__":
    main()
