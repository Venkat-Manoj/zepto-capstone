# Zepto Data & ML Coursework Capstone — Exploratory PCA + K-Means Clustering Report

- **Generated (UTC):** 2026-12-05T08:15:12.198491+00:00
- **Dataset:** `data_pipeline\outputs\cleaned_books.csv` (`69` records, SHA-256: `d5bb51bc6d15e940...`)
- **Scope Warning:** Exploratory clustering on Books to Scrape demo catalogue (NOT real-market commercial segmentation).

## 1. Feature Selection & Preprocessing

- **Selected features:** `['price_inr', 'rating']` (median-imputed + `StandardScaler`) and `['category']` (most-frequent-imputed + `OneHotEncoder`).
- **Excluded columns:**
  - `title`: unique identifier per book.
  - `price_gbp`: exact linear multiple of `price_inr` (`1 GBP = 105.50 INR`).
  - `in_stock`: zero-variance column (`True` for all 69 books).
- **Missing values observed:** `{'title': 0, 'price_gbp': 0, 'price_inr': 0, 'rating': 0, 'in_stock': 0, 'category': 0}`

## 2. PCA Dimensionality Reduction

- **Input encoded dimensions:** `5`
- **Dimensions retained (>= 90% target):** `3`
- **Cumulative variance retained:** `92.80%`
- **Per-component explained variance:** `[0.4263, 0.3455, 0.1563, 0.072, 0.0]`

## 3. K-Means Model Selection (k=2..8, n_init=20, seed=42)

| k | Silhouette Score | Inertia (WCSS) | Calinski-Harabasz | Davies-Bouldin |
|---:|---:|---:|---:|---:|
| 2 | 0.2788 | 113.8107 | 31.6696 | 1.4040 |
| 3 | 0.3481 | 74.1446 | 41.5978 | 1.0026 |
| 4 | 0.3611 | 55.0641 | 44.2833 | 0.8981 |
| 5 | 0.3757 | 43.6294 | 45.4657 | 0.8939 |
| 6 | 0.3852 | 37.0885 | 44.3407 | 0.8360 |
| 7 | 0.3824 | 32.3793 | 43.1556 | 0.8237 |
| 8 | 0.3682 | 28.4374 | 42.6467 | 0.8518 |

**Selected `k = 6`** (highest silhouette score `0.3852` across `k=2..8`).

## 4. Cluster Profiles

| Cluster | Size | Share (%) | Avg Price (INR) | Median Price (INR) | Avg Price (GBP) | Avg Rating | Dominant Category |
|---:|---:|---:|---:|---:|---:|---:|---|
| C0 | 12 | 17.4% | 5502.70 | 5626.31 | 52.16 | 4.08 | Mystery (75.0%) |
| C1 | 11 | 15.9% | 2337.69 | 2431.78 | 22.16 | 3.73 | Mystery (100.0%) |
| C2 | 16 | 23.2% | 4773.55 | 4800.78 | 45.25 | 1.94 | Historical Fiction (43.8%) |
| C3 | 12 | 17.4% | 3061.43 | 2975.10 | 29.02 | 4.67 | Historical Fiction (91.7%) |
| C4 | 7 | 10.1% | 2581.74 | 2725.06 | 24.47 | 2.43 | Historical Fiction (100.0%) |
| C5 | 11 | 15.9% | 2056.20 | 2026.66 | 19.49 | 1.27 | Mystery (81.8%) |

## Category Composition & Sample Titles

- **Cluster 0 (`n=12`):** Categories: `Mystery: 9, Travel: 2, Historical Fiction: 1`. Examples: *Full Moon over Noah’s Ark: An Odyssey to Mount Ararat and Beyond; A Year in Provence (Provence #1); Sharp Objects*.
- **Cluster 1 (`n=11`):** Categories: `Mystery: 11`. Examples: *Poisonous (Max Revere Novels #3); Most Wanted; Playing with Fire*.
- **Cluster 2 (`n=16`):** Categories: `Historical Fiction: 7, Travel: 6, Mystery: 3`. Examples: *It's Only the Himalayas; See America: A Celebration of Our National Parks & Treasured Sites; Vagabonding: An Uncommon Guide to the Art of Long-Term World Travel*.
- **Cluster 3 (`n=12`):** Categories: `Historical Fiction: 11, Travel: 1`. Examples: *1,000 Places to See Before You Die; Mrs. Houdini; The Marriage of Opposites*.
- **Cluster 4 (`n=7`):** Categories: `Historical Fiction: 7`. Examples: *Forever and Forever: The Courtship of Henry Longfellow and Fanny Appleton; Love, Lies and Spies; Lilac Girls*.
- **Cluster 5 (`n=11`):** Categories: `Mystery: 9, Travel: 2`. Examples: *The Great Railway Bazaar; The Road to Little Dribbling: Adventures of an American in Britain (Notes From a Small Island #2); In a Dark, Dark Wood*.

## 5. Practical Interpretation & Limitations

- Silhouette scores across `k=2..8` peak at a modest value (`0.3852`), reflecting weak-to-moderate separation because Books to Scrape assigns prices and ratings randomly within categories.
- With only 69 scraped books across 3 categories (`Mystery`: 32, `Historical Fiction`: 26, `Travel`: 11), finer clusters represent exploratory price/rating/category bands rather than statistically stable market segments.
- Treated strictly as exploratory catalogue profiling; not a commercial pricing or merchandising recommendation.
