# The Internet's Memory

**Wikipedia Attention Spike Prediction Engine**
CS4135 Data Science Technologies semester project, UMT Lahore

## About the project

Sometimes a Wikipedia topic suddenly gets much more attention than usual—for example after a major product launch or news event. We call that jump an attention spike.

This project tracks **20 English Wikipedia articles** over about a year (`2025-12-16` to `2026-12-15`, 7,300 daily records) along with **1,712 Hacker News stories**, and predicts whether an article will have an attention spike in the **next 7 days**.

It only predicts Wikipedia attention, not social media virality, likes, shares, or search volume.

The app originally used a FastAPI backend and React frontend (both kept in `backend/` and `frontend/` for reference). It now also runs as a single Streamlit app (`streamlit_app.py`) so it can be deployed easily on Streamlit Community Cloud.

## Target definition

The target is `attention_spike_next_7d`, predicted at the end of day `t` using only data up to day `t` (UTC):

- **Baseline:** median daily views over the last 28 days (`t-27` to `t`).
- **Spike day:** a day in `t+1` to `t+7` with views at least **3× the baseline** and at least **2,000 views**.
- **Label:** `1` if there is at least one spike day in the next 7 days, otherwise `0`.

## Model and features

The saved model at `models/final_model.joblib` is a scikit-learn `Pipeline`:

- `ColumnTransformer` with `StandardScaler` on numeric features (`views`, `baseline_28d`, `views_avg_3d`, `views_avg_7d`, `views_growth_ratio`, `day_of_week`, `month`, `hn_stories_24h`, `hn_stories_72h`) and `OneHotEncoder(handle_unknown="ignore")` on `article_title`.
- `RandomForestClassifier` (`n_estimators=500`, `max_depth=15`, `min_samples_leaf=8`, `class_weight="balanced_subsample"`, `random_state=42`).

### Test set results (1,320 rows, 2026-10-04 to 2026-12-08)

| Model | CV PR-AUC | Precision | Recall | F1 Score | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.4343 | 0.2143 | 0.2727 | 0.2400 | 0.1326 |
| Random Forest (used in app) | 0.2153 | 0.4667 | 0.3182 | 0.3784 | 0.2765 |
| Gradient Boosting | 0.2173 | 0.2326 | 0.4545 | 0.3077 | 0.2785 |

## What's in the Streamlit app

- **Overview:** summary numbers, 90-day sparkline, daily pageviews, spikes by article, and methodology overview.
- **Attention Analytics:** topic/date filters, log-scale toggle, multi-article comparison, single-article chart with 28-day baseline and 3× threshold, Hacker News counts, and CSV download.
- **Spike Prediction:** form for the 10 model features, buttons to load a real latest day or spike day from `model_ready_dataset.csv`, probability gauge, and class probabilities.
- **Model Performance:** model comparison charts, tuning/scaling results, confusion matrix, precision–recall curve, test prediction table, and feature importances from the saved model.
- **About the Project:** target definition, model settings, data sources, collection/EDA summaries, limitations, and team.

## Folder structure

```text
streamlit_app.py        Streamlit dashboard entry point
.streamlit/config.toml  Dark theme settings
requirements.txt        Python packages for the Streamlit app
models/                 Trained model (final_model.joblib)
data/raw/               Raw Wikipedia and Hacker News CSVs
data/processed/         Cleaned datasets and evaluation results
collectors/             Scripts for fetching Wikipedia and HN data
notebooks/              Collection, cleaning, EDA, and modelling notebooks
report/                 Project reports
backend/                Original FastAPI backend (reference)
frontend/               Original React + Vite frontend (reference)
```

## How to run locally (PowerShell)

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open `http://localhost:8501` if it does not open automatically.

## Deploying on Streamlit Community Cloud

1. Push `streamlit_app.py`, `.streamlit/config.toml`, `requirements.txt`, `models/final_model.joblib`, `data/processed/`, and `README.md` to GitHub.
2. Go to https://share.streamlit.io/ and sign in with GitHub.
3. Click **Create app** and set:
   - **Repository:** `Hasnaat-Dev/The-Internets-memory`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
4. In **Advanced settings**, use Python 3.11 or newer (needed for `scikit-learn==1.10.0`).
5. Deploy. No API keys or secrets are needed.

## Data sources and notes

- **Wikimedia Pageviews API** for daily English Wikipedia views (human traffic only).
- **Hacker News Search API (Algolia)** for story IDs and UTC timestamps, turned into 24h and 72h counts.
- We do not use HN points or comment counts as model features because the API only returns current values, which would leak future information.

Data credit: Wikimedia, Hacker News, and Algolia.

## Limitations

- Sudden events often cause Wikipedia spikes with no warning.
- Only about one year of data on 20 topics, so results may not generalize well.
- Hacker News counts are a weak signal and exclude deleted stories.
- Bot traffic counted as human can cause fake spikes.
- The test period is short (22 actual spikes).

## Team

- Muhammad Hasnaat (999): frontend, deployment, data collection and integration pipeline
- Muhammad Ahmed (976): data collection and cleaning, FastAPI backend
- Hafsa Imran Butt (984): EDA, model training, tuning, and testing
