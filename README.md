# The Internet's Memory

**Wikipedia Attention Spike Prediction Engine**  
CS4135 Data Science Technologies semester project, UMT Lahore

The project has been migrated from the original React + Vite + FastAPI prototype into a single, integrated **Python + Streamlit** web application ready for free deployment on **Streamlit Community Cloud**. It preserves the original trained Random Forest pipeline (`models/final_model.joblib`), processed datasets (`data/processed/`), analytics, prediction logic, and dark-themed dashboard design.

## What is this project about?

Sometimes a topic suddenly gets way more attention than usual. A company launches a major product, for example, and its Wikipedia page jumps far above its typical daily traffic before returning to normal. We call that jump an **attention spike**.

This dashboard tracks **20 English Wikipedia articles** over **365 days** (`2025-12-16` to `2026-12-15`, 7,300 historical records) alongside **1,712 matched Hacker News stories**, and estimates how likely an article is to experience an attention spike in the **next 7 days**.

> **Scope note:** This model predicts Wikipedia reading attention only. It does not predict social media virality, likes, shares, or search volume.

## Target Definition

The target column is `attention_spike_next_7d`. Each prediction is made at the end of day `t`, using only data available up to that day (UTC):

- **Baseline:** 28-day rolling median of the article's daily views (days `t-27` to `t`).
- **Spike day:** A day in `t+1 … t+7` with views **≥ 3× the baseline** and **≥ 2,000 views**.
- **Label:** `1` if there is at least one spike day in the next 7 days, otherwise `0`.

## Model & Features

The deployed artifact is `models/final_model.joblib`, a scikit-learn `Pipeline`:

1. **`ColumnTransformer` preprocessor**
   - `StandardScaler` on 9 numeric/calendar/Hacker News features:
     `views`, `baseline_28d`, `views_avg_3d`, `views_avg_7d`, `views_growth_ratio`, `day_of_week`, `month`, `hn_stories_24h`, `hn_stories_72h`
   - `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on `article_title`
2. **`RandomForestClassifier`** (`n_estimators=500`, `max_depth=15`, `min_samples_leaf=8`, `class_weight="balanced_subsample"`, `random_state=42`)

### Held-Out Time-Based Test Results (1,320 rows, 2026-10-04 → 2026-12-08)

| Model | CV PR-AUC | Precision | Recall | F1 Score | Test PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.4343 | 0.2143 | 0.2727 | 0.2400 | 0.1326 |
| **Random Forest (Deployed)** | **0.2153** | **0.4667** | **0.3182** | **0.3784** | **0.2765** |
| Gradient Boosting | 0.2173 | 0.2326 | 0.4545 | 0.3077 | 0.2785 |

## Dashboard Pages

- **Overview:** Hero banner with 90-day live sparkline and 7-day horizon badge, 4 KPI cards (total articles, historical records, spike events, normal cases), daily pageviews trend, ranked article spike bar chart, and methodology overview.
- **Attention Analytics:** Interactive topic and date filters, log-scale toggle, multi-article comparison chart, article-level deep dive (daily views vs. 28-day median baseline, 3× threshold, and spike markers), Hacker News mention timelines, and downloadable summary table.
- **Spike Prediction:** Real-time inference using `models/final_model.joblib` with identical feature validation, optional 1-click loader for real historical snapshots (`data/processed/model_ready_dataset.csv`), auto-compute growth ratio toggle, probability ring gauge, class probabilities, and historical percentile context.
- **Model Performance:** Live metrics from `test_predictions.csv`, tuned model comparison, before/after tuning chart, feature scaling impact, confusion matrix, precision–recall curve, test predictions explorer, and trained Random Forest feature importances.
- **About the Project:** Project objective, target definition, dynamic model hyperparameters, data sources/policies, collection & EDA summaries, limitations, and team credits.

## Project Structure

```text
streamlit_app.py        Root Streamlit entry point (deployed app)
.streamlit/config.toml  Dark navy/indigo theme & server configuration
requirements.txt        Lean Python dependencies for Streamlit Cloud
models/
  final_model.joblib    Trained Random Forest pipeline (scikit-learn 1.10.0)
data/
  processed/            Cleaned datasets, spike analysis, model results
  raw/                  Raw collected Wikipedia & Hacker News CSVs
collectors/             Original Wikimedia & Hacker News collector scripts
notebooks/              Data collection, cleaning, EDA, and feature notebooks
report/                 Project deliverables
backend/                Original FastAPI backend (kept for reference; not needed for Streamlit)
frontend/               Original React + Vite frontend (kept for reference; not needed for Streamlit)
```

## Run Locally (Windows PowerShell)

```powershell
# 1. Activate the virtual environment
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app from the repository root
streamlit run streamlit_app.py
```

The app will open automatically at `http://localhost:8501`.

## Deploy to Streamlit Community Cloud

1. Commit and push all required files (`streamlit_app.py`, `.streamlit/config.toml`, `requirements.txt`, `models/final_model.joblib`, `data/processed/*.csv`, and `README.md`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app** and enter:
   - **Repository:** `Hasnaat-Dev/The-Internets-memory`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
4. Open **Advanced settings** and ensure a compatible Python version is selected (3.11+ supported by `scikit-learn==1.10.0`; 3.12 or 3.13 recommended, matching your environment if needed).
5. Click **Deploy!** No secrets or API keys are required.

## Data Sources, Policies & Ethics

- **Wikimedia Pageviews API** (daily human traffic for English Wikipedia articles).
- **Hacker News Search API by Algolia** (story IDs and UTC timestamps converted to 24h/72h counts).
- We deliberately do **not** use Hacker News scores or comment counts as model features because the API returns present-day values rather than point-in-time historical snapshots, which would cause data leakage.
- Only official APIs are used; no web scraping, paywall bypassing, or private data collection.

Data credit: Wikimedia, Hacker News, and Algolia.

## Limitations

- Sudden real-world events often trigger Wikipedia spikes with no prior warning signal.
- The model learns from ~1 year of data across 20 selected topics, limiting generalization to other domains or multi-year seasonality.
- Hacker News counts are a weak, incomplete signal and exclude deleted stories.
- Bot traffic misclassified as human can create false spikes.
- The held-out test window is short (22 actual spikes across 1,320 rows), so evaluation metrics carry uncertainty.

## Team

- **Muhammad Hasnaat (999):** Frontend, deployment, and data collection/integration pipeline
- **Muhammad Ahmed (976):** Data collection and cleaning, FastAPI backend
- **Hafsa Imran Butt (984):** EDA, model training, tuning, and testing
