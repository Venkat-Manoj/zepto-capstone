# Retail Data & AI Capstone

An academic Masai × IIT Patna AI/ML course capstone. This is an educational project, not an official Zepto company product. Its catalogue exercise uses Books to Scrape, whose prices and ratings are randomized demo values rather than real retail data.

## Project modules

- **Data pipeline:** collects Books to Scrape catalogue records, cleans them, stores them in SQLite, and produces SQL and pandas outputs. The fixed GBP-to-INR conversion is a project assumption, not a live exchange rate.
- **Analytics:** explores and models the Titanic dataset, including train-only preprocessing and model evaluation; it also runs exploratory PCA and K-Means on the small Books to Scrape catalogue. The clusters are not validated customer segments.
- **Policy assistant:** retrieves passages from eight local policy documents using sentence embeddings and ChromaDB. Its default response generation is deterministic mock text based on retrieved context; it is not a fully LLM-generated assistant. An optional real-LLM path exists behind configuration.

MLflow tracking uses a local FileStore. No live LLM provider is needed for the default assistant path.

## Setup

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the analytics tests and project structure check from the repository root:

```bash
python -m pytest analytics/tests -q
python verify_project.py
```

The verified analytics suite has 6 tests. GitHub Actions also runs the analytics tests and structure/history checks. See [the CI workflow](.github/workflows/ci.yml).

## Run a module

The data-pipeline command requires network access to Books to Scrape and writes generated outputs under `data_pipeline/`:

```bash
python data_pipeline/pipeline.py
```

Run the Titanic analysis in order:

```bash
python analytics/01_eda.py
python analytics/02_modeling.py
```

The optional catalogue analysis and local MLflow verification are documented in [analytics/README.md](analytics/README.md).

Build the policy index and start the local API:

```bash
cd support_assistant
python ingest.py
python -m uvicorn main:app --reload --port 7860
```

The default assistant uses local retrieval and deterministic mock generation. Configure the optional real-LLM mode only if you intentionally want provider-backed generation.

## Verified scope and limitations

- The repository is merged into [`main`](https://github.com/Venkat-Manoj/zepto-capstone/tree/main) through [PR #2](https://github.com/Venkat-Manoj/zepto-capstone/pull/2).
- Analytics tests: **6 passed**. The feature-branch CI run [#47549344674](https://github.com/Venkat-Manoj/zepto-capstone/actions/runs/47549344674) passed analytics tests, structure verification, and Git history validation.
- The Books to Scrape dataset is a small demonstration catalogue. Its randomly assigned prices and ratings do not support real retail or customer-segmentation claims.
- The assistant is an educational document-retrieval demonstration, not an official Zepto service.
