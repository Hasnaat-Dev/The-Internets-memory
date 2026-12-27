"""The Internet's Memory — Wikipedia Attention Spike Prediction Engine.

Streamlit migration of the CS4135 Data Science Technologies project
(originally React + Vite frontend with FastAPI backend).
Reuses the trained Random Forest pipeline at ``models/final_model.joblib``
and processed datasets under ``data/processed/``.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# Page config (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="The Internet's Memory — Attention Spike Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Project paths & constants
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_PATH = PROJECT_DIR / "models" / "final_model.joblib"

# Exact article list supported by the trained model (matches backend/main.py)
ALLOWED_ARTICLES: list[str] = [
    "Artificial_intelligence",
    "Machine_learning",
    "Python_(programming_language)",
    "Internet",
    "Wikipedia",
    "Climate_change",
    "Renewable_energy",
    "Electric_vehicle",
    "SpaceX",
    "NASA",
    "Mars",
    "Moon",
    "Solar_energy",
    "Cryptocurrency",
    "Bitcoin",
    "World_War_II",
    "Albert_Einstein",
    "Computer",
    "Smartphone",
    "Social_media",
]

FEATURE_COLUMNS: list[str] = [
    "article_title",
    "views",
    "baseline_28d",
    "views_avg_3d",
    "views_avg_7d",
    "views_growth_ratio",
    "day_of_week",
    "month",
    "hn_stories_24h",
    "hn_stories_72h",
]

NUMERIC_FEATURE_LABELS: dict[str, str] = {
    "views": "Previous day views",
    "baseline_28d": "28-day median views",
    "views_avg_3d": "3-day average views",
    "views_avg_7d": "7-day average views",
    "views_growth_ratio": "Views growth ratio",
    "day_of_week": "Day of week",
    "month": "Month",
    "hn_stories_24h": "HN stories (24h)",
    "hn_stories_72h": "HN stories (72h)",
}

DAY_NAMES = [
    "0 — Monday",
    "1 — Tuesday",
    "2 — Wednesday",
    "3 — Thursday",
    "4 — Friday",
    "5 — Saturday",
    "6 — Sunday",
]

MONTH_NAMES = [
    "1 — January",
    "2 — February",
    "3 — March",
    "4 — April",
    "5 — May",
    "6 — June",
    "7 — July",
    "8 — August",
    "9 — September",
    "10 — October",
    "11 — November",
    "12 — December",
]

# Default sample input (matches original React frontend initialForm)
DEFAULT_INPUT: dict[str, Any] = {
    "article_title": "Artificial_intelligence",
    "views": 5000.0,
    "baseline_28d": 3000.0,
    "views_avg_3d": 4500.0,
    "views_avg_7d": 4200.0,
    "views_growth_ratio": 1.67,
    "day_of_week": 0,
    "month": 12,
    "hn_stories_24h": 2,
    "hn_stories_72h": 5,
}

NAV_ITEMS = [
    "Overview",
    "Attention Analytics",
    "Spike Prediction",
    "Model Performance",
    "About the Project",
]

NAV_LABELS = {
    "Overview": "⌂  Overview",
    "Attention Analytics": "▤  Attention Analytics",
    "Spike Prediction": "◎  Spike Prediction",
    "Model Performance": "◈  Model Performance",
    "About the Project": "ⓘ  About the Project",
}

METHODOLOGY_STEPS = [
    (
        "Data Collection",
        "Daily English Wikipedia pageviews (human traffic) and Hacker News story activity across 20 tracked topics.",
    ),
    (
        "Feature Engineering",
        "Rolling 3-day and 7-day averages, 28-day median baseline, growth ratio, HN activity counts, and calendar fields.",
    ),
    (
        "Machine Learning",
        "A tuned Random Forest classifier pipeline with StandardScaler and OneHotEncoder separates spikes from normal days.",
    ),
    (
        "Prediction Horizon",
        "Predicts at the end of day t whether at least one attention spike occurs during the next 7 days.",
    ),
]

# Dark Navy / Indigo palette faithful to the original hero & brand identity
COLORS = {
    "bg": "#0B1020",
    "surface": "#121830",
    "surface_alt": "#161E3B",
    "border": "#232E52",
    "text": "#E8ECF8",
    "muted": "#94A3B8",
    "accent": "#6675E8",
    "accent_dark": "#4F5FD5",
    "accent_soft": "#A9B6FF",
    "slate": "#64748B",
    "green": "#22C55E",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "grid": "rgba(148, 163, 184, 0.12)",
}

# ---------------------------------------------------------------------------
# Formatting & UI helpers
# ---------------------------------------------------------------------------


def format_article(name: str) -> str:
    return str(name).replace("_", " ")


def format_int(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{int(round(float(value))):,}"


def get_risk_band(probability_pct: float) -> tuple[str, str, str]:
    """UI display bands matching original App.jsx (not a model output)."""
    if probability_pct >= 70:
        return "high", "High risk", COLORS["red"]
    if probability_pct >= 40:
        return "medium", "Moderate risk", COLORS["amber"]
    return "low", "Low risk", COLORS["green"]


def base_plotly_layout(height: int = 340, margin: dict[str, int] | None = None) -> dict[str, Any]:
    return {
        "template": "plotly_dark",
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, system-ui, sans-serif", "color": COLORS["text"], "size": 12},
        "margin": margin or {"l": 12, "r": 12, "t": 20, "b": 12},
        "hoverlabel": {
            "bgcolor": "#161E3B",
            "bordercolor": "#334173",
            "font": {"color": "#E8ECF8", "size": 12},
        },
        "xaxis": {
            "gridcolor": COLORS["grid"],
            "zerolinecolor": COLORS["grid"],
            "linecolor": COLORS["border"],
            "tickfont": {"color": COLORS["muted"], "size": 11},
        },
        "yaxis": {
            "gridcolor": COLORS["grid"],
            "zerolinecolor": COLORS["grid"],
            "linecolor": "rgba(0,0,0,0)",
            "tickfont": {"color": COLORS["muted"], "size": 11},
        },
    }


def apply_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');

        :root {{
            --bg: {COLORS['bg']};
            --surface: {COLORS['surface']};
            --surface-alt: {COLORS['surface_alt']};
            --border: {COLORS['border']};
            --text: {COLORS['text']};
            --muted: {COLORS['muted']};
            --accent: {COLORS['accent']};
            --accent-soft: {COLORS['accent_soft']};
            --green: {COLORS['green']};
            --amber: {COLORS['amber']};
            --red: {COLORS['red']};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
            color: var(--text);
        }}

        .stApp {{
            background:
                radial-gradient(circle at 12% 0%, rgba(79, 95, 213, 0.14), transparent 38%),
                radial-gradient(circle at 92% 8%, rgba(41, 54, 132, 0.18), transparent 34%),
                var(--bg);
        }}

        .block-container {{
            max-width: 1320px;
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }}

        /* Hide default Streamlit chrome while keeping sidebar toggle */
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        header[data-testid="stHeader"] {{
            background: rgba(11, 16, 32, 0.72);
            backdrop-filter: blur(10px);
        }}

        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background: #0E1428;
            border-right: 1px solid var(--border);
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.2rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }}

        .brand-box {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 4px 4px 20px 4px;
            border-bottom: 1px solid var(--border);
            margin-bottom: 18px;
        }}
        .brand-icon {{
            display: grid;
            place-items: center;
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: linear-gradient(140deg, #6675E8, #293684);
            color: #fff;
            font-size: 18px;
            flex-shrink: 0;
            box-shadow: 0 6px 18px rgba(79, 95, 213, 0.35);
        }}
        .brand-box strong {{
            display: block;
            font-family: 'Manrope', 'Inter', sans-serif;
            font-size: 14px;
            color: #F1F5FF;
            letter-spacing: -0.2px;
        }}
        .brand-box small {{
            display: block;
            color: var(--muted);
            font-size: 11px;
            margin-top: 2px;
        }}

        .nav-section-label {{
            color: var(--muted);
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 4px 4px 8px 4px;
        }}

        /* Restyle sidebar radio as clean navigation buttons */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 4px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            display: flex;
            align-items: center;
            padding: 10px 12px;
            border-radius: 9px;
            border: 1px solid transparent;
            background: transparent;
            cursor: pointer;
            transition: background 0.16s ease, border-color 0.16s ease;
            margin: 0 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: rgba(102, 117, 232, 0.10);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background: rgba(102, 117, 232, 0.18);
            border-color: rgba(102, 117, 232, 0.35);
            box-shadow: inset 3px 0 0 #6675E8;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            font-size: 13.5px !important;
            font-weight: 500 !important;
            color: #CBD5E1 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }}

        .sidebar-status {{
            margin-top: 22px;
            padding: 12px 13px;
            border-radius: 10px;
            background: var(--surface);
            border: 1px solid var(--border);
            font-size: 12px;
            color: #CBD5E1;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }}
        .status-dot.ok {{ background: var(--green); box-shadow: 0 0 8px rgba(34, 197, 94, 0.7); }}
        .status-dot.err {{ background: var(--red); box-shadow: 0 0 8px rgba(239, 68, 68, 0.7); }}

        /* Topbar */
        .topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            padding: 11px 18px;
            margin-bottom: 18px;
            border-radius: 12px;
            background: rgba(18, 24, 48, 0.85);
            border: 1px solid var(--border);
        }}
        .breadcrumb {{
            font-size: 12.5px;
            color: var(--muted);
        }}
        .breadcrumb strong {{
            color: #F1F5FF;
            font-weight: 600;
        }}
        .topbar-right {{
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }}
        .project-label {{
            font-size: 12px;
            color: var(--muted);
        }}
        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 500;
            background: rgba(22, 30, 59, 0.9);
            border: 1px solid var(--border);
            color: #E2E8F0;
        }}

        /* Hero banner */
        .hero-card {{
            padding: 30px 32px;
            border-radius: 18px;
            background: linear-gradient(125deg, #151D45 0%, #243177 65%, #2E3D93 100%);
            border: 1px solid rgba(169, 182, 255, 0.22);
            box-shadow: 0 20px 50px -28px rgba(41, 54, 132, 0.85);
            margin-bottom: 18px;
        }}
        .hero-eyebrow {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(169, 182, 255, 0.16);
            color: #C7D2FE;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 12px;
        }}
        .hero-title {{
            font-family: 'Manrope', 'Inter', sans-serif;
            font-size: clamp(26px, 3vw, 36px);
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.9px;
            line-height: 1.15;
            margin: 0 0 10px 0;
        }}
        .hero-sub {{
            color: #CBD5F5;
            font-size: 14.5px;
            line-height: 1.65;
            max-width: 56ch;
            margin: 0;
        }}
        .horizon-badge {{
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            border-left: 2px dashed rgba(169, 182, 255, 0.55);
            padding: 12px 10px 12px 20px;
            text-align: center;
            height: 100%;
        }}
        .horizon-badge strong {{
            font-family: 'Manrope', 'Inter', sans-serif;
            font-size: 48px;
            font-weight: 800;
            line-height: 1;
            color: #FFFFFF;
        }}
        .horizon-badge span {{
            font-size: 11.5px;
            color: #CBD5F5;
            margin-top: 6px;
        }}

        /* Stat KPI cards */
        .kpi-card {{
            position: relative;
            overflow: hidden;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 10px;
            box-shadow: 0 8px 24px -18px rgba(0, 0, 0, 0.65);
        }}
        .kpi-card::before {{
            content: "";
            position: absolute;
            inset: 0 0 auto 0;
            height: 3px;
            background: var(--accent);
        }}
        .kpi-card.slate::before {{ background: #64748B; }}
        .kpi-card.amber::before {{ background: var(--amber); }}
        .kpi-card.green::before {{ background: var(--green); }}
        .kpi-card.red::before {{ background: var(--red); }}
        .kpi-label {{
            font-size: 12.5px;
            color: var(--muted);
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}
        .kpi-value {{
            font-family: 'Manrope', 'Inter', sans-serif;
            font-size: 30px;
            font-weight: 800;
            letter-spacing: -0.7px;
            color: #F8FAFC;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-note {{
            font-size: 11.5px;
            color: var(--muted);
            margin-top: 7px;
        }}

        /* Panel cards */
        .panel-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 20px 22px;
            margin-bottom: 14px;
        }}
        .panel-card h3 {{
            font-family: 'Manrope', 'Inter', sans-serif;
            font-size: 15.5px;
            font-weight: 700;
            color: #F1F5FF;
            margin: 0 0 4px 0;
        }}
        .panel-card p.sub {{
            font-size: 12.5px;
            color: var(--muted);
            margin: 0 0 8px 0;
            line-height: 1.5;
        }}

        .section-heading {{
            font-family: 'Manrope', 'Inter', sans-serif;
            font-size: 20px;
            font-weight: 700;
            color: #F1F5FF;
            letter-spacing: -0.35px;
            margin: 18px 0 12px 0;
        }}

        /* Methodology cards */
        .method-card {{
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 20px;
            height: 100%;
            min-height: 158px;
        }}
        .method-step {{
            display: inline-grid;
            place-items: center;
            width: 28px;
            height: 28px;
            border-radius: 50%;
            background: rgba(102, 117, 232, 0.22);
            color: #C7D2FE;
            font-size: 12px;
            font-weight: 700;
            margin-bottom: 12px;
        }}
        .method-card h4 {{
            font-family: 'Manrope', 'Inter', sans-serif;
            font-size: 14.5px;
            font-weight: 700;
            color: #F1F5FF;
            margin: 0 0 6px 0;
        }}
        .method-card p {{
            font-size: 12.5px;
            color: var(--muted);
            line-height: 1.55;
            margin: 0;
        }}

        /* Prediction verdict badges */
        .verdict-badge {{
            display: inline-block;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 700;
            margin-top: 8px;
        }}
        .verdict-badge.spike {{
            background: rgba(239, 68, 68, 0.16);
            color: #FCA5A5;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }}
        .verdict-badge.normal {{
            background: rgba(34, 197, 94, 0.14);
            color: #86EFAC;
            border: 1px solid rgba(34, 197, 94, 0.35);
        }}
        .risk-pill {{
            display: inline-block;
            padding: 5px 12px;
            border-radius: 7px;
            font-size: 12px;
            font-weight: 600;
        }}
        .risk-pill.low {{
            background: rgba(34, 197, 94, 0.15);
            color: #86EFAC;
        }}
        .risk-pill.medium {{
            background: rgba(245, 158, 11, 0.16);
            color: #FCD34D;
        }}
        .risk-pill.high {{
            background: rgba(239, 68, 68, 0.18);
            color: #FCA5A5;
        }}

        /* Buttons & inputs */
        .stButton > button, .stFormSubmitButton > button {{
            border-radius: 9px;
            font-weight: 600;
            border: 1px solid var(--border);
            transition: all 0.18s ease;
        }}
        .stFormSubmitButton > button[kind="primary"],
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #5A6AE0, #3F51B5);
            border-color: rgba(169, 182, 255, 0.35);
            color: #FFFFFF;
        }}
        .stFormSubmitButton > button[kind="primary"]:hover,
        .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, #6A79ED, #4B5CC9);
            border-color: rgba(169, 182, 255, 0.55);
        }}

        /* Streamlit native containers with border */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: var(--surface);
            border: 1px solid var(--border) !important;
            border-radius: 14px !important;
        }}

        /* Info/meta footer */
        .app-footer {{
            margin-top: 2.5rem;
            padding-top: 1rem;
            border-top: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            font-size: 12px;
            color: var(--muted);
        }}
        .app-footer strong {{
            color: #E2E8F0;
        }}

        /* Small compact info strip */
        .meta-strip {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 10px;
            margin: 8px 0 18px 0;
        }}
        .meta-chip {{
            background: rgba(18, 24, 48, 0.85);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 10px 14px;
        }}
        .meta-chip span {{
            display: block;
            font-size: 11px;
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .meta-chip strong {{
            display: block;
            font-size: 13.5px;
            color: #E8ECF8;
            margin-top: 2px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached model & dataset loaders
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def load_model() -> tuple[Any | None, str | None]:
    """Load the trained Random Forest pipeline from models/final_model.joblib."""
    if not MODEL_PATH.exists():
        return None, f"Model file not found at `{MODEL_PATH.relative_to(PROJECT_DIR)}`."
    try:
        loaded = joblib.load(MODEL_PATH)
        return loaded, None
    except Exception as exc:
        return None, f"Failed to load trained model: {exc}"


@st.cache_data(show_spinner=False)
def load_csv(filename: str, parse_dates: list[str] | None = None) -> tuple[pd.DataFrame | None, str | None]:
    """Safely read a CSV from data/processed/ using relative repository paths."""
    path = DATA_DIR / filename
    if not path.exists():
        return None, f"Dataset not found: `data/processed/{filename}`"
    try:
        df = pd.read_csv(path, parse_dates=parse_dates)
        return df, None
    except Exception as exc:
        return None, f"Failed to load `data/processed/{filename}`: {exc}"


def extract_feature_importances(model: Any) -> pd.DataFrame | None:
    """Extract real feature importances from the trained Random Forest pipeline."""
    try:
        if not hasattr(model, "named_steps"):
            return None
        pre = model.named_steps.get("preprocessor")
        rf = model.named_steps.get("model")
        if pre is None or rf is None or not hasattr(rf, "feature_importances_"):
            return None
        raw_names = pre.get_feature_names_out()
        importances = rf.feature_importances_
        rows = []
        for raw_name, imp in zip(raw_names, importances):
            if raw_name.startswith("num__"):
                key = raw_name.replace("num__", "", 1)
                rows.append(
                    {
                        "feature": NUMERIC_FEATURE_LABELS.get(key, key),
                        "raw_name": key,
                        "group": "Numeric / Calendar / HN",
                        "importance": float(imp),
                    }
                )
            elif raw_name.startswith("cat__article_title_"):
                art = raw_name.replace("cat__article_title_", "", 1)
                rows.append(
                    {
                        "feature": format_article(art),
                        "raw_name": art,
                        "group": "Article indicator",
                        "importance": float(imp),
                    }
                )
            else:
                rows.append(
                    {
                        "feature": raw_name,
                        "raw_name": raw_name,
                        "group": "Other",
                        "importance": float(imp),
                    }
                )
        return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    except Exception:
        return None


def compute_analytics_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Replicate backend/main.py /analytics computations exactly."""
    valid = df.dropna(subset=["attention_spike_next_7d"])
    daily = df.groupby("date", as_index=False)["views"].sum().sort_values("date")
    spike_counts = (
        valid.groupby("article_title")["attention_spike_next_7d"]
        .agg(spikes="sum", labelled_days="count")
        .reset_index()
    )
    spike_counts["spikes"] = spike_counts["spikes"].astype(int)
    spike_counts["spike_rate_pct"] = np.where(
        spike_counts["labelled_days"] > 0,
        (spike_counts["spikes"] / spike_counts["labelled_days"]) * 100,
        0.0,
    )
    article_totals = (
        df.groupby("article_title")["views"]
        .agg(total_views="sum", avg_daily_views="mean", max_daily_views="max")
        .reset_index()
    )
    article_summary = (
        article_totals.merge(spike_counts, on="article_title", how="left")
        .sort_values(["spikes", "total_views"], ascending=[False, False])
        .reset_index(drop=True)
    )
    spike_cases = int(valid["attention_spike_next_7d"].sum())
    normal_cases = int((valid["attention_spike_next_7d"] == 0).sum())
    labelled_total = spike_cases + normal_cases
    return {
        "total_articles": int(df["article_title"].nunique()),
        "total_records": int(len(df)),
        "labelled_total": labelled_total,
        "spike_cases": spike_cases,
        "normal_cases": normal_cases,
        "spike_rate_pct": (spike_cases / labelled_total * 100) if labelled_total else 0.0,
        "date_start": df["date"].min(),
        "date_end": df["date"].max(),
        "daily_views": daily,
        "article_summary": article_summary,
    }


def predict_attention_spike(model: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Run prediction matching backend/main.py /predict logic exactly."""
    input_df = pd.DataFrame([payload])[FEATURE_COLUMNS]
    probabilities = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    spike_index = classes.index(1)
    normal_index = classes.index(0)
    spike_probability = float(probabilities[spike_index])
    normal_probability = float(probabilities[normal_index])
    prediction = int(model.predict(input_df)[0])
    return {
        "article_title": payload["article_title"],
        "prediction": prediction,
        "result": (
            "Attention Spike Predicted"
            if prediction == 1
            else "No Attention Spike Predicted"
        ),
        "spike_probability": round(spike_probability * 100, 2),
        "normal_probability": round(normal_probability * 100, 2),
        "model": "Random Forest",
    }


# ---------------------------------------------------------------------------
# Reusable chart builders
# ---------------------------------------------------------------------------


def make_hero_sparkline(daily: pd.DataFrame) -> go.Figure:
    recent = daily.tail(90)
    fig = go.Figure(
        go.Scatter(
            x=recent["date"],
            y=recent["views"],
            mode="lines",
            line={"color": "#A9B6FF", "width": 2.4, "shape": "spline"},
            fill="tozeroy",
            fillcolor="rgba(102, 117, 232, 0.24)",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>%{y:,.0f} views<extra></extra>",
        )
    )
    fig.update_layout(
        height=132,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 0, "r": 0, "t": 6, "b": 4},
        xaxis={"visible": False},
        yaxis={"visible": False},
        showlegend=False,
        hovermode="x unified",
        hoverlabel={
            "bgcolor": "#151D45",
            "bordercolor": "#6675E8",
            "font": {"color": "#FFFFFF", "size": 12},
        },
    )
    return fig


def make_daily_views_chart(daily: pd.DataFrame, log_scale: bool = False, height: int = 330) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=daily["date"],
            y=daily["views"],
            mode="lines",
            name="Daily views",
            line={"color": "#6675E8", "width": 2.3},
            fill="tozeroy",
            fillcolor="rgba(102, 117, 232, 0.20)",
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>%{y:,.0f} views<extra></extra>",
        )
    )
    layout = base_plotly_layout(height=height)
    layout["yaxis"]["title"] = "Total Daily Views"
    if log_scale:
        layout["yaxis"]["type"] = "log"
    layout["hovermode"] = "x unified"
    fig.update_layout(**layout)
    return fig


def make_article_spikes_bar(article_summary: pd.DataFrame, height: int = 370) -> go.Figure:
    ranked = article_summary.sort_values("spikes", ascending=False).copy()
    ranked["label"] = ranked["article_title"].apply(format_article)
    max_spikes = int(ranked["spikes"].max()) if len(ranked) else 0
    bar_colors = [
        "#6675E8" if (s == max_spikes and max_spikes > 0) else "#3B4A9E"
        for s in ranked["spikes"]
    ]
    fig = go.Figure(
        go.Bar(
            x=ranked["label"],
            y=ranked["spikes"],
            marker={"color": bar_colors, "line": {"color": "rgba(169,182,255,0.2)", "width": 0.6}},
            customdata=np.stack([ranked["spike_rate_pct"], ranked["total_views"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Spike events: %{y}<br>"
                "Spike rate: %{customdata[0]:.2f}%<br>"
                "Total views: %{customdata[1]:,.0f}<extra></extra>"
            ),
        )
    )
    layout = base_plotly_layout(height=height, margin={"l": 12, "r": 12, "t": 16, "b": 100})
    layout["xaxis"]["tickangle"] = -40
    layout["yaxis"]["title"] = "Recorded Spike Events"
    layout["yaxis"]["dtick"] = max(5, int(np.ceil(max_spikes / 6 / 5) * 5)) if max_spikes > 0 else 1
    fig.update_layout(**layout)
    return fig


def make_probability_ring(probability_pct: float, ring_color: str) -> go.Figure:
    clamped = min(100.0, max(0.0, probability_pct))
    fig = go.Figure(
        go.Pie(
            values=[clamped, max(0.0, 100.0 - clamped)],
            hole=0.76,
            sort=False,
            direction="clockwise",
            rotation=0,
            marker={"colors": [ring_color, "#1E2949"], "line": {"width": 0}},
            textinfo="none",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=210,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        showlegend=False,
        annotations=[
            {
                "text": (
                    f"<b style='font-size:28px;color:#F8FAFC'>{clamped:.1f}%</b>"
                    "<br><span style='font-size:11px;color:#94A3B8'>spike probability</span>"
                ),
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"family": "Manrope, Inter, sans-serif"},
            }
        ],
    )
    return fig


def kpi_card_html(label: str, value: str, note: str, tone: str = "indigo", icon: str = "") -> str:
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_note = html.escape(note)
    icon_html = f"<span>{html.escape(icon)}</span>" if icon else ""
    return (
        f'<div class="kpi-card {html.escape(tone)}">'
        f'<div class="kpi-label"><span>{safe_label}</span>{icon_html}</div>'
        f'<div class="kpi-value">{safe_value}</div>'
        f'<div class="kpi-note">{safe_note}</div>'
        f"</div>"
    )


def render_methodology_grid() -> None:
    cols = st.columns(4)
    for idx, (col, (title, text)) in enumerate(zip(cols, METHODOLOGY_STEPS), start=1):
        with col:
            st.markdown(
                f"""
                <div class="method-card">
                    <div class="method-step">{idx}</div>
                    <h4>{html.escape(title)}</h4>
                    <p>{html.escape(text)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Page renderers
# ---------------------------------------------------------------------------


def render_overview(
    analytics: dict[str, Any],
    hn_df: pd.DataFrame | None,
    tuned_df: pd.DataFrame | None,
) -> None:
    # Hero banner matching original React App.jsx
    with st.container():
        st.markdown('<div class="hero-card">', unsafe_allow_html=True)
        h_left, h_mid, h_right = st.columns([2.2, 1.5, 0.7], gap="medium")
        with h_left:
            st.markdown(
                """
                <span class="hero-eyebrow">CS4135 · Data Science Technologies</span>
                <h1 class="hero-title">Online Attention Intelligence</h1>
                <p class="hero-sub">
                    Monitor historical Wikipedia attention patterns and predict emerging
                    attention spikes using pageview momentum and Hacker News activity.
                </p>
                """,
                unsafe_allow_html=True,
            )
        with h_mid:
            st.plotly_chart(
                make_hero_sparkline(analytics["daily_views"]),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
            n_days = min(90, len(analytics["daily_views"]))
            st.caption(f"Recorded daily pageviews, last {n_days} days")
        with h_right:
            st.markdown(
                """
                <div class="horizon-badge">
                    <strong>7</strong>
                    <span>day prediction<br/>horizon</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # 4 Primary KPI cards (matches original statCards)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            kpi_card_html(
                "Total Articles",
                format_int(analytics["total_articles"]),
                "Wikipedia topics tracked",
                tone="indigo",
                icon="📄",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            kpi_card_html(
                "Historical Records",
                format_int(analytics["total_records"]),
                "Daily pageview history",
                tone="slate",
                icon="🗄️",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card_html(
                "Spike Events",
                format_int(analytics["spike_cases"]),
                f"{analytics['spike_rate_pct']:.1f}% of labelled cases",
                tone="amber",
                icon="📈",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        normal_pct = 100.0 - analytics["spike_rate_pct"]
        st.markdown(
            kpi_card_html(
                "Normal Cases",
                format_int(analytics["normal_cases"]),
                f"{normal_pct:.1f}% of labelled cases",
                tone="green",
                icon="✅",
            ),
            unsafe_allow_html=True,
        )

    # Compact context metadata strip
    date_span = f"{analytics['date_start']:%Y-%m-%d} → {analytics['date_end']:%Y-%m-%d}"
    hn_count = f"{len(hn_df):,}" if hn_df is not None else "—"
    rf_f1 = "—"
    if tuned_df is not None and "Model" in tuned_df.columns:
        rf_rows = tuned_df[tuned_df["Model"].str.contains("Random Forest", case=False, na=False)]
        if len(rf_rows):
            rf_f1 = f"{float(rf_rows['F1 Score'].iloc[0]):.3f} (PR-AUC {float(rf_rows['PR-AUC'].iloc[0]):.3f})"

    st.markdown(
        f"""
        <div class="meta-strip">
            <div class="meta-chip"><span>Coverage Window</span><strong>{html.escape(date_span)}</strong></div>
            <div class="meta-chip"><span>Hacker News Stories</span><strong>{html.escape(hn_count)} matched</strong></div>
            <div class="meta-chip"><span>Production Model</span><strong>Random Forest (500 trees)</strong></div>
            <div class="meta-chip"><span>Held-Out Test F1</span><strong>{html.escape(rf_f1)}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Main charts (same two headline charts as React dashboard)
    st.markdown('<div class="section-heading">Attention analytics</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("#### Daily Wikipedia Pageviews")
        st.caption(
            f"Aggregate human pageviews across all {analytics['total_articles']} tracked articles "
            f"({len(analytics['daily_views'])} days of history)."
        )
        st.plotly_chart(
            make_daily_views_chart(analytics["daily_views"], height=310),
            width="stretch", theme=None,
        )

    with st.container(border=True):
        st.markdown("#### Article Attention Spike Analysis")
        st.caption("Ranked from most to fewest recorded spikes. Hover over any bar for rate and view totals.")
        st.plotly_chart(
            make_article_spikes_bar(analytics["article_summary"], height=360),
            width="stretch", theme=None,
        )

    st.markdown('<div class="section-heading">Methodology</div>', unsafe_allow_html=True)
    render_methodology_grid()


def render_analytics(
    wsa_df: pd.DataFrame,
    analytics: dict[str, Any],
    hn_df: pd.DataFrame | None,
) -> None:
    st.markdown('<div class="section-heading" style="margin-top:0">Attention Analytics</div>', unsafe_allow_html=True)
    st.caption(
        "Explore aggregate pageview trends, compare multiple Wikipedia topics, and drill into "
        "article-level baselines, 3× spike thresholds, and Hacker News activity."
    )

    min_d = wsa_df["date"].min().date()
    max_d = wsa_df["date"].max().date()

    f1, f2, f3 = st.columns([2.2, 1.4, 0.8])
    with f1:
        selected_articles = st.multiselect(
            "Filter Wikipedia topics",
            options=ALLOWED_ARTICLES,
            default=ALLOWED_ARTICLES,
            format_func=format_article,
        )
    with f2:
        date_range = st.date_input(
            "Date range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )
    with f3:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        log_scale = st.toggle("Log scale", value=False)

    if not selected_articles:
        st.warning("Select at least one Wikipedia article to display analytics.")
        return

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_d, max_d

    filtered = wsa_df[
        (wsa_df["article_title"].isin(selected_articles))
        & (wsa_df["date"].dt.date >= start_d)
        & (wsa_df["date"].dt.date <= end_d)
    ].copy()

    if filtered.empty:
        st.info("No records match the current filter selection.")
        return

    filtered_summary = compute_analytics_summary(filtered)
    daily = filtered_summary["daily_views"]
    peak_row = daily.loc[daily["views"].idxmax()]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            kpi_card_html("Filtered Views", format_int(daily["views"].sum()), f"{len(selected_articles)} topics", "indigo"),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            kpi_card_html("Avg Daily Views", format_int(daily["views"].mean()), f"{len(daily)} days selected", "slate"),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            kpi_card_html("Peak Day Views", format_int(peak_row["views"]), f"{peak_row['date']:%Y-%m-%d}", "amber"),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            kpi_card_html(
                "Spike Events",
                format_int(filtered_summary["spike_cases"]),
                f"{filtered_summary['spike_rate_pct']:.2f}% of labelled days",
                "green",
            ),
            unsafe_allow_html=True,
        )

    tab_agg, tab_article, tab_table = st.tabs(
        ["Aggregate Trends", "Article-Level Deep Dive", "Summary Table & HN Activity"]
    )

    with tab_agg:
        with st.container(border=True):
            st.markdown("#### Daily Wikipedia Pageviews")
            st.plotly_chart(
                make_daily_views_chart(daily, log_scale=log_scale, height=340),
                width="stretch", theme=None,
            )

        with st.container(border=True):
            st.markdown("#### Spike Events by Article")
            st.plotly_chart(
                make_article_spikes_bar(filtered_summary["article_summary"], height=370),
                width="stretch", theme=None,
            )

        # Multi-article comparison trend (limit to 8 for clarity)
        comp_articles = selected_articles[:8]
        if len(comp_articles) > 1:
            with st.container(border=True):
                st.markdown("#### Multi-Article Pageview Comparison")
                if len(selected_articles) > 8:
                    st.caption("Showing the first 8 selected articles for visual clarity.")
                comp_df = filtered[filtered["article_title"].isin(comp_articles)].copy()
                comp_df["Topic"] = comp_df["article_title"].apply(format_article)
                fig_comp = px.line(
                    comp_df,
                    x="date",
                    y="views",
                    color="Topic",
                    color_discrete_sequence=[
                        "#6675E8", "#34D399", "#F59E0B", "#F87171",
                        "#38BDF8", "#C084FC", "#FB7185", "#A3E635",
                    ],
                )
                layout = base_plotly_layout(height=360)
                layout["yaxis"]["title"] = "Daily Views"
                if log_scale:
                    layout["yaxis"]["type"] = "log"
                layout["legend"] = {"orientation": "h", "y": -0.22, "font": {"color": "#CBD5E1", "size": 11}}
                layout["hovermode"] = "x unified"
                fig_comp.update_layout(**layout)
                st.plotly_chart(fig_comp, width="stretch", theme=None)

    with tab_article:
        art_choice = st.selectbox(
            "Select an article to inspect",
            options=selected_articles,
            format_func=format_article,
            key="deep_dive_article",
        )
        art_df = filtered[filtered["article_title"] == art_choice].sort_values("date").copy()
        art_df["threshold_3x"] = np.maximum(art_df["baseline_28d"] * 3.0, 2000.0)
        art_valid = art_df.dropna(subset=["attention_spike_next_7d"])
        art_spikes = art_valid[art_valid["attention_spike_next_7d"] == 1]

        peak_art = art_df.loc[art_df["views"].idxmax()]
        median_base = art_df["baseline_28d"].median()

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            st.markdown(
                kpi_card_html("Total Views", format_int(art_df["views"].sum()), format_article(art_choice), "indigo"),
                unsafe_allow_html=True,
            )
        with a2:
            st.markdown(
                kpi_card_html("Median 28d Baseline", format_int(median_base), "Rolling median views", "slate"),
                unsafe_allow_html=True,
            )
        with a3:
            st.markdown(
                kpi_card_html("Peak Day", format_int(peak_art["views"]), f"{peak_art['date']:%Y-%m-%d}", "amber"),
                unsafe_allow_html=True,
            )
        with a4:
            rate = (len(art_spikes) / len(art_valid) * 100) if len(art_valid) else 0.0
            st.markdown(
                kpi_card_html("Spike Labels (next 7d)", f"{len(art_spikes)}", f"{rate:.2f}% of {len(art_valid)} labelled days", "green"),
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown(f"#### {format_article(art_choice)} — Views vs. Baseline & 3× Threshold")
            st.caption(
                "Dots highlight days where an attention spike occurred within the next 7 days "
                "(target label `attention_spike_next_7d = 1`)."
            )
            fig_art = go.Figure()
            fig_art.add_trace(
                go.Scatter(
                    x=art_df["date"],
                    y=art_df["views"],
                    name="Daily views",
                    mode="lines",
                    line={"color": "#6675E8", "width": 2.1},
                    fill="tozeroy",
                    fillcolor="rgba(102, 117, 232, 0.14)",
                )
            )
            if art_df["baseline_28d"].notna().any():
                fig_art.add_trace(
                    go.Scatter(
                        x=art_df["date"],
                        y=art_df["baseline_28d"],
                        name="28d median baseline",
                        mode="lines",
                        line={"color": "#94A3B8", "width": 1.6, "dash": "dot"},
                    )
                )
                fig_art.add_trace(
                    go.Scatter(
                        x=art_df["date"],
                        y=art_df["threshold_3x"],
                        name="Spike threshold (max(3× base, 2k))",
                        mode="lines",
                        line={"color": "#F59E0B", "width": 1.4, "dash": "dash"},
                    )
                )
            if not art_spikes.empty:
                fig_art.add_trace(
                    go.Scatter(
                        x=art_spikes["date"],
                        y=art_spikes["views"],
                        name="Next-7d spike label",
                        mode="markers",
                        marker={"color": "#EF4444", "size": 7, "line": {"color": "#FEE2E2", "width": 0.8}},
                    )
                )
            layout = base_plotly_layout(height=380)
            layout["yaxis"]["title"] = "Daily Views"
            if log_scale:
                layout["yaxis"]["type"] = "log"
            layout["hovermode"] = "x unified"
            layout["legend"] = {"orientation": "h", "y": -0.22, "font": {"color": "#CBD5E1", "size": 11}}
            fig_art.update_layout(**layout)
            st.plotly_chart(fig_art, width="stretch", theme=None)

        # Hacker News activity for this article
        if hn_df is not None and "search_topic" in hn_df.columns:
            art_hn = hn_df[hn_df["search_topic"] == art_choice].copy()
            with st.container(border=True):
                st.markdown(f"#### Hacker News Mentions — {format_article(art_choice)}")
                if art_hn.empty:
                    st.info("No matching Hacker News stories recorded for this topic in the collected dataset.")
                else:
                    art_hn["month"] = art_hn["created_at"].dt.tz_convert("UTC").dt.strftime("%Y-%m")
                    monthly_hn = art_hn.groupby("month", as_index=False)["story_id"].count()
                    monthly_hn.columns = ["Month", "Stories"]
                    fig_hn = go.Figure(
                        go.Bar(
                            x=monthly_hn["Month"],
                            y=monthly_hn["Stories"],
                            marker={"color": "#38BDF8"},
                            hovertemplate="<b>%{x}</b><br>%{y} HN stories<extra></extra>",
                        )
                    )
                    layout_hn = base_plotly_layout(height=250)
                    layout_hn["yaxis"]["title"] = "Stories"
                    fig_hn.update_layout(**layout_hn)
                    st.plotly_chart(fig_hn, width="stretch", theme=None)
                    st.caption(
                        f"Total matched stories for {format_article(art_choice)}: **{len(art_hn):,}**. "
                        "Note: The ML model uses only 24h/72h story *counts*, never current HN points or comments."
                    )

    with tab_table:
        summary_tbl = filtered_summary["article_summary"].copy()
        summary_tbl["Article"] = summary_tbl["article_title"].apply(format_article)
        display_tbl = summary_tbl[
            ["Article", "total_views", "avg_daily_views", "max_daily_views", "labelled_days", "spikes", "spike_rate_pct"]
        ].rename(
            columns={
                "total_views": "Total Views",
                "avg_daily_views": "Avg Daily Views",
                "max_daily_views": "Peak Day Views",
                "labelled_days": "Labelled Days",
                "spikes": "Spike Events",
                "spike_rate_pct": "Spike Rate (%)",
            }
        )
        st.dataframe(
            display_tbl.style.format(
                {
                    "Total Views": "{:,.0f}",
                    "Avg Daily Views": "{:,.1f}",
                    "Peak Day Views": "{:,.0f}",
                    "Labelled Days": "{:,.0f}",
                    "Spike Events": "{:,.0f}",
                    "Spike Rate (%)": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download article summary CSV",
            data=display_tbl.to_csv(index=False).encode("utf-8"),
            file_name="article_attention_summary.csv",
            mime="text/csv",
        )

        if hn_df is not None and "search_topic" in hn_df.columns:
            st.markdown("#### Hacker News Story Volume by Topic")
            hn_counts = (
                hn_df.groupby("search_topic", as_index=False)["story_id"]
                .count()
                .rename(columns={"story_id": "stories"})
                .sort_values("stories", ascending=False)
            )
            hn_counts["topic"] = hn_counts["search_topic"].apply(format_article)
            fig_hnt = go.Figure(
                go.Bar(
                    x=hn_counts["topic"],
                    y=hn_counts["stories"],
                    marker={"color": "#38BDF8"},
                    hovertemplate="<b>%{x}</b><br>%{y} HN stories<extra></extra>",
                )
            )
            layout_hnt = base_plotly_layout(height=320, margin={"l": 12, "r": 12, "t": 14, "b": 100})
            layout_hnt["xaxis"]["tickangle"] = -40
            layout_hnt["yaxis"]["title"] = "Matched Stories"
            fig_hnt.update_layout(**layout_hnt)
            st.plotly_chart(fig_hnt, width="stretch", theme=None)


def render_prediction(
    model: Any | None,
    model_error: str | None,
    model_ready_df: pd.DataFrame | None,
) -> None:
    st.markdown('<div class="section-heading" style="margin-top:0">Spike Prediction</div>', unsafe_allow_html=True)
    st.caption(
        "Estimate the probability of a Wikipedia attention spike within the next 7 days using the "
        "trained Random Forest pipeline (`models/final_model.joblib`)."
    )

    if model is None:
        st.error(f"Prediction service unavailable. {model_error or 'Model could not be loaded.'}")
        return

    # Initialize session state values matching original frontend initialForm
    if "pred_inputs" not in st.session_state:
        st.session_state["pred_inputs"] = dict(DEFAULT_INPUT)
    if "pred_result" not in st.session_state:
        st.session_state["pred_result"] = None
    if "pred_snapshot_note" not in st.session_state:
        st.session_state["pred_snapshot_note"] = "Default example values (from original app)."

    col_form, col_result = st.columns([1.65, 1.0], gap="large")

    with col_form:
        # Optional quick-load real snapshot bar from processed model_ready_dataset.csv
        with st.container(border=True):
            st.markdown("#### Quick-Fill from Real Dataset (Optional)")
            st.caption(
                "Load an actual historical observation for any tracked topic to test the model with "
                "realistic values, or edit any field manually below."
            )
            q1, q2, q3 = st.columns([1.5, 1.0, 1.0])
            with q1:
                preset_article = st.selectbox(
                    "Topic",
                    options=ALLOWED_ARTICLES,
                    index=ALLOWED_ARTICLES.index(st.session_state["pred_inputs"]["article_title"]),
                    format_func=format_article,
                    key="preset_article",
                    label_visibility="collapsed",
                )
            with q2:
                load_latest = st.button(
                    "Load latest day",
                    width="stretch",
                    disabled=model_ready_df is None,
                )
            with q3:
                load_spike = st.button(
                    "Load real spike day",
                    width="stretch",
                    disabled=model_ready_df is None,
                )

            if model_ready_df is not None and (load_latest or load_spike):
                sub = model_ready_df[model_ready_df["article_title"] == preset_article].sort_values("date")
                if load_spike:
                    spike_sub = sub[sub["attention_spike_next_7d"] == 1]
                    chosen = spike_sub.iloc[-1] if not spike_sub.empty else sub.iloc[-1]
                    kind = "most recent labelled spike day" if not spike_sub.empty else "latest day (no spikes in dataset)"
                else:
                    chosen = sub.iloc[-1]
                    kind = "latest labelled observation"
                st.session_state["pred_inputs"] = {
                    "article_title": str(chosen["article_title"]),
                    "views": float(chosen["views"]),
                    "baseline_28d": float(max(chosen["baseline_28d"], 1.0)),
                    "views_avg_3d": float(chosen["views_avg_3d"]),
                    "views_avg_7d": float(chosen["views_avg_7d"]),
                    "views_growth_ratio": float(round(chosen["views_growth_ratio"], 4)),
                    "day_of_week": int(chosen["day_of_week"]),
                    "month": int(chosen["month"]),
                    "hn_stories_24h": int(chosen["hn_stories_24h"]),
                    "hn_stories_72h": int(chosen["hn_stories_72h"]),
                }
                actual_lbl = "Spike (1)" if int(chosen["attention_spike_next_7d"]) == 1 else "No Spike (0)"
                st.session_state["pred_snapshot_note"] = (
                    f"Loaded {format_article(preset_article)} — {kind} "
                    f"({chosen['date']:%Y-%m-%d}, actual label: {actual_lbl})."
                )
                st.session_state["pred_result"] = None
                st.rerun()

            st.caption(f"Current values: {st.session_state['pred_snapshot_note']}")

        # Main prediction form with exact feature schema & validation matching backend/main.py
        cur = st.session_state["pred_inputs"]
        with st.container(border=True):
            st.markdown("#### Model Input Features")
            st.caption("All 10 features required by `models/final_model.joblib` (validated identically to the FastAPI schema).")

            with st.form("prediction_form"):
                article_title = st.selectbox(
                    "Wikipedia article",
                    options=ALLOWED_ARTICLES,
                    index=ALLOWED_ARTICLES.index(cur["article_title"]) if cur["article_title"] in ALLOWED_ARTICLES else 0,
                    format_func=format_article,
                )

                c1, c2 = st.columns(2)
                with c1:
                    views = st.number_input("Previous day views", min_value=0.0, value=float(cur["views"]), step=100.0, format="%.0f")
                    views_avg_3d = st.number_input("3-day average views", min_value=0.0, value=float(cur["views_avg_3d"]), step=100.0, format="%.2f")
                    views_growth_ratio = st.number_input(
                        "Views growth ratio (views ÷ baseline)",
                        min_value=0.0,
                        value=float(cur["views_growth_ratio"]),
                        step=0.05,
                        format="%.4f",
                    )
                    hn_stories_24h = st.number_input("Hacker News stories (24 h)", min_value=0, value=int(cur["hn_stories_24h"]), step=1)
                    day_of_week = st.selectbox(
                        "Day of week (0–6)",
                        options=list(range(7)),
                        index=int(cur["day_of_week"]),
                        format_func=lambda i: DAY_NAMES[i],
                    )
                with c2:
                    baseline_28d = st.number_input("28-day median views (must be > 0)", min_value=1.0, value=max(1.0, float(cur["baseline_28d"])), step=100.0, format="%.2f")
                    views_avg_7d = st.number_input("7-day average views", min_value=0.0, value=float(cur["views_avg_7d"]), step=100.0, format="%.2f")
                    auto_ratio = st.checkbox("Auto-compute growth ratio from views ÷ baseline", value=False)
                    hn_stories_72h = st.number_input("Hacker News stories (72 h)", min_value=0, value=int(cur["hn_stories_72h"]), step=1)
                    month = st.selectbox(
                        "Month (1–12)",
                        options=list(range(1, 13)),
                        index=int(cur["month"]) - 1,
                        format_func=lambda m: MONTH_NAMES[m - 1],
                    )

                submitted = st.form_submit_button("Generate prediction", type="primary", width="stretch")

            if submitted:
                effective_ratio = (views / baseline_28d) if auto_ratio else views_growth_ratio
                if baseline_28d <= 0:
                    st.error("28-day median baseline must be greater than 0.")
                elif hn_stories_24h > hn_stories_72h:
                    st.warning("Note: `hn_stories_24h` is higher than `hn_stories_72h` — double-check your inputs if unintended.")
                payload = {
                    "article_title": article_title,
                    "views": float(views),
                    "baseline_28d": float(baseline_28d),
                    "views_avg_3d": float(views_avg_3d),
                    "views_avg_7d": float(views_avg_7d),
                    "views_growth_ratio": float(effective_ratio),
                    "day_of_week": int(day_of_week),
                    "month": int(month),
                    "hn_stories_24h": int(hn_stories_24h),
                    "hn_stories_72h": int(hn_stories_72h),
                }
                st.session_state["pred_inputs"] = payload
                try:
                    with st.spinner("Running Random Forest model…"):
                        st.session_state["pred_result"] = {
                            "output": predict_attention_spike(model, payload),
                            "inputs": payload,
                        }
                except Exception as exc:
                    st.session_state["pred_result"] = None
                    st.error(f"Prediction failed: {exc}")

    # Result column
    with col_result:
        with st.container(border=True):
            st.markdown("#### Prediction Result")
            stored = st.session_state.get("pred_result")
            if not stored:
                st.markdown(
                    """
                    <div style="padding: 46px 14px; text-align: center; color: #94A3B8;">
                        <div style="font-size: 36px; margin-bottom: 10px;">◎</div>
                        <div style="font-size: 13.5px; font-weight: 500; color: #CBD5E1;">Ready to predict</div>
                        <div style="font-size: 12.5px; margin-top: 6px;">
                            Configure the article features and click <strong>Generate prediction</strong> to run the model.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                res = stored["output"]
                inp = stored["inputs"]
                prob = float(res["spike_probability"])
                risk_level, risk_label, risk_color = get_risk_band(prob)
                verdict_cls = "spike" if res["prediction"] == 1 else "normal"

                st.markdown(
                    f"""
                    <div style="text-align:center;">
                        <div style="font-size:13px; color:#94A3B8;">{html.escape(format_article(res['article_title']))}</div>
                        <span class="verdict-badge {verdict_cls}">{html.escape(res['result'])}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.plotly_chart(
                    make_probability_ring(prob, risk_color),
                    width="stretch",
                    theme=None,
                    config={"displayModeBar": False},
                )

                st.markdown(
                    f"""
                    <div style="text-align:center; margin-top:-6px;">
                        <span class="risk-pill {risk_level}">{html.escape(risk_label)}</span>
                        <div style="font-size:11px; color:#94A3B8; margin-top:10px; line-height:1.5;">
                            Risk bands (UI display only): low &lt; 40%, moderate 40% to &lt; 70%, high ≥ 70%.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.divider()
                st.markdown("**Class Probabilities**")
                pc1, pc2 = st.columns(2)
                pc1.metric("No Spike (0)", f"{res['normal_probability']:.2f}%")
                pc2.metric("Spike (1)", f"{res['spike_probability']:.2f}%")

                st.divider()
                st.markdown("**Input Signal Snapshot**")
                ratio = inp["views_growth_ratio"]
                st.write(f"- **Views / Baseline:** {inp['views']:,.0f} vs {inp['baseline_28d']:,.0f} (`{ratio:.2f}×`)")
                st.write(f"- **3d / 7d Avg Views:** {inp['views_avg_3d']:,.0f} / {inp['views_avg_7d']:,.0f}")
                st.write(f"- **HN Activity (24h / 72h):** {inp['hn_stories_24h']} / {inp['hn_stories_72h']} stories")
                st.write(f"- **Model Used:** {res['model']} (`final_model.joblib`)")

                # Contextual comparison against article's historical baseline distribution
                if model_ready_df is not None:
                    hist = model_ready_df[model_ready_df["article_title"] == inp["article_title"]]
                    if not hist.empty:
                        hist_ratio_med = float(hist["views_growth_ratio"].median())
                        hist_views_med = float(hist["views"].median())
                        pct_rank = float((hist["views"] <= inp["views"]).mean() * 100)
                        st.caption(
                            f"Historically for **{format_article(inp['article_title'])}**: "
                            f"median views = {hist_views_med:,.0f} (your input is at the **{pct_rank:.0f}th percentile**), "
                            f"median growth ratio = {hist_ratio_med:.2f}×."
                        )


def render_model_performance(
    model: Any | None,
    tuned_df: pd.DataFrame | None,
    before_after_df: pd.DataFrame | None,
    scaling_df: pd.DataFrame | None,
    test_pred_df: pd.DataFrame | None,
) -> None:
    st.markdown('<div class="section-heading" style="margin-top:0">Model Performance & Diagnostics</div>', unsafe_allow_html=True)
    st.caption(
        "Evaluation metrics loaded directly from saved experiment results in `data/processed/` "
        "and the trained Random Forest pipeline in `models/final_model.joblib`."
    )

    # Top-line metrics computed live from test_predictions.csv
    if test_pred_df is not None and not test_pred_df.empty:
        y_true = test_pred_df["attention_spike_next_7d"].astype(int)
        y_pred = test_pred_df["predicted_spike"].astype(int)
        y_prob = test_pred_df["spike_probability"].astype(float)

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        pr_auc = average_precision_score(y_true, y_prob)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(kpi_card_html("Test Precision", f"{prec:.3f}", "7 / 15 predicted spikes true", "indigo"), unsafe_allow_html=True)
        with m2:
            st.markdown(kpi_card_html("Test Recall", f"{rec:.3f}", "7 / 22 actual spikes caught", "amber"), unsafe_allow_html=True)
        with m3:
            st.markdown(kpi_card_html("Test F1 Score", f"{f1:.3f}", "Harmonic mean of P & R", "green"), unsafe_allow_html=True)
        with m4:
            st.markdown(kpi_card_html("Test PR-AUC", f"{pr_auc:.3f}", f"{len(test_pred_df):,} held-out rows", "slate"), unsafe_allow_html=True)

    tab_cmp, tab_diag, tab_fi = st.tabs(
        ["Model Comparison", "Test Set Diagnostics", "Feature Importances"]
    )

    with tab_cmp:
        if tuned_df is not None:
            with st.container(border=True):
                st.markdown("#### Tuned Model Comparison (Time-Based Test Split)")
                st.caption("All models were tuned using time-based cross-validation to avoid future data leakage.")
                long_df = tuned_df.melt(
                    id_vars="Model",
                    value_vars=["CV PR-AUC", "Precision", "Recall", "F1 Score", "PR-AUC"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_t = px.bar(
                    long_df,
                    x="Metric",
                    y="Score",
                    color="Model",
                    barmode="group",
                    color_discrete_sequence=["#64748B", "#6675E8", "#34D399"],
                )
                layout_t = base_plotly_layout(height=350)
                layout_t["yaxis"]["range"] = [0, 0.58]
                layout_t["legend"] = {"orientation": "h", "y": -0.2, "font": {"color": "#CBD5E1"}}
                fig_t.update_layout(**layout_t)
                st.plotly_chart(fig_t, width="stretch", theme=None)

                st.dataframe(
                    tuned_df.style.format(
                        {c: "{:.4f}" for c in tuned_df.columns if c != "Model"}
                    ),
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.warning("`tuned_model_results.csv` not found.")

        c_left, c_right = st.columns([1.4, 1.0])
        with c_left:
            if before_after_df is not None:
                with st.container(border=True):
                    st.markdown("#### F1 Score: Before vs. After Tuning")
                    fig_ba = go.Figure()
                    fig_ba.add_trace(
                        go.Bar(
                            name="Before Tuning",
                            x=before_after_df["Model"],
                            y=before_after_df["F1 Score_Before"],
                            marker={"color": "#475569"},
                        )
                    )
                    fig_ba.add_trace(
                        go.Bar(
                            name="After Tuning",
                            x=before_after_df["Model"],
                            y=before_after_df["F1 Score_After"],
                            marker={"color": "#6675E8"},
                        )
                    )
                    layout_ba = base_plotly_layout(height=300)
                    layout_ba["barmode"] = "group"
                    layout_ba["yaxis"]["title"] = "F1 Score"
                    layout_ba["legend"] = {"orientation": "h", "y": -0.22, "font": {"color": "#CBD5E1"}}
                    fig_ba.update_layout(**layout_ba)
                    st.plotly_chart(fig_ba, width="stretch", theme=None)
        with c_right:
            if scaling_df is not None:
                with st.container(border=True):
                    st.markdown("#### Feature Scaling Impact")
                    fig_sc = go.Figure()
                    fig_sc.add_trace(
                        go.Bar(
                            name="CV PR-AUC",
                            x=scaling_df["Approach"],
                            y=scaling_df["CV PR-AUC"],
                            marker={"color": "#38BDF8"},
                        )
                    )
                    fig_sc.add_trace(
                        go.Bar(
                            name="Test PR-AUC",
                            x=scaling_df["Approach"],
                            y=scaling_df["Test PR-AUC"],
                            marker={"color": "#A9B6FF"},
                        )
                    )
                    layout_sc = base_plotly_layout(height=300)
                    layout_sc["barmode"] = "group"
                    layout_sc["yaxis"]["title"] = "PR-AUC"
                    layout_sc["legend"] = {"orientation": "h", "y": -0.22, "font": {"color": "#CBD5E1"}}
                    fig_sc.update_layout(**layout_sc)
                    st.plotly_chart(fig_sc, width="stretch", theme=None)

        st.info(
            "Why Random Forest was selected for deployment: It achieved the highest test **Precision (0.467)** "
            "and highest test **F1 Score (0.378)** while remaining competitive in **PR-AUC (0.276)** on the "
            "imbalanced test set (22 spikes out of 1,320 rows, ~1.67% spike rate)."
        )

    with tab_diag:
        if test_pred_df is None or test_pred_df.empty:
            st.warning("`test_predictions.csv` not found.")
        else:
            y_true = test_pred_df["attention_spike_next_7d"].astype(int)
            y_pred = test_pred_df["predicted_spike"].astype(int)
            y_prob = test_pred_df["spike_probability"].astype(float)

            d1, d2 = st.columns(2)
            with d1:
                with st.container(border=True):
                    st.markdown("#### Confusion Matrix (Held-Out Test Set)")
                    cm = confusion_matrix(y_true, y_pred)
                    labels = [["TN: " + f"{cm[0,0]:,}", "FP: " + f"{cm[0,1]:,}"],
                              ["FN: " + f"{cm[1,0]:,}", "TP: " + f"{cm[1,1]:,}"]]
                    fig_cm = go.Figure(
                        go.Heatmap(
                            z=cm,
                            x=["Predicted: No Spike", "Predicted: Spike"],
                            y=["Actual: No Spike", "Actual: Spike"],
                            text=labels,
                            texttemplate="%{text}",
                            textfont={"size": 14, "color": "#FFFFFF"},
                            colorscale=[[0, "#141D3A"], [0.4, "#3B4A9E"], [1.0, "#6675E8"]],
                            showscale=False,
                        )
                    )
                    layout_cm = base_plotly_layout(height=320)
                    layout_cm["yaxis"]["autorange"] = "reversed"
                    fig_cm.update_layout(**layout_cm)
                    st.plotly_chart(fig_cm, width="stretch", theme=None)
            with d2:
                with st.container(border=True):
                    st.markdown("#### Precision–Recall Curve")
                    precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_prob)
                    baseline_rate = float(y_true.mean())
                    fig_pr = go.Figure()
                    fig_pr.add_trace(
                        go.Scatter(
                            x=recall_vals,
                            y=precision_vals,
                            mode="lines",
                            name=f"Random Forest (PR-AUC = {average_precision_score(y_true, y_prob):.3f})",
                            line={"color": "#6675E8", "width": 2.4},
                            fill="tozeroy",
                            fillcolor="rgba(102, 117, 232, 0.16)",
                        )
                    )
                    fig_pr.add_trace(
                        go.Scatter(
                            x=[0, 1],
                            y=[baseline_rate, baseline_rate],
                            mode="lines",
                            name=f"Random baseline ({baseline_rate:.3f})",
                            line={"color": "#94A3B8", "width": 1.4, "dash": "dash"},
                        )
                    )
                    layout_pr = base_plotly_layout(height=320)
                    layout_pr["xaxis"]["title"] = "Recall"
                    layout_pr["yaxis"]["title"] = "Precision"
                    layout_pr["yaxis"]["range"] = [0, 1.02]
                    layout_pr["legend"] = {"orientation": "h", "y": -0.25, "font": {"color": "#CBD5E1"}}
                    fig_pr.update_layout(**layout_pr)
                    st.plotly_chart(fig_pr, width="stretch", theme=None)

            with st.container(border=True):
                st.markdown("#### Test Period Predictions Explorer")
                only_interesting = st.checkbox("Show only actual or predicted spike rows", value=True)
                view_tp = test_pred_df.copy()
                if only_interesting:
                    view_tp = view_tp[
                        (view_tp["attention_spike_next_7d"] == 1) | (view_tp["predicted_spike"] == 1)
                    ]
                view_tp = view_tp.sort_values("spike_probability", ascending=False).copy()
                view_tp["Article"] = view_tp["article_title"].apply(format_article)
                view_tp["Date"] = view_tp["date"].dt.strftime("%Y-%m-%d")
                view_tp["Spike Prob (%)"] = view_tp["spike_probability"] * 100
                st.dataframe(
                    view_tp[["Date", "Article", "attention_spike_next_7d", "predicted_spike", "Spike Prob (%)"]]
                    .rename(
                        columns={
                            "attention_spike_next_7d": "Actual Spike",
                            "predicted_spike": "Predicted Spike",
                        }
                    )
                    .style.format({"Spike Prob (%)": "{:.2f}%"}),
                    width="stretch",
                    hide_index=True,
                )
                st.download_button(
                    "Download full test predictions CSV",
                    data=test_pred_df.to_csv(index=False).encode("utf-8"),
                    file_name="test_predictions.csv",
                    mime="text/csv",
                )

    with tab_fi:
        fi_df = extract_feature_importances(model) if model is not None else None
        if fi_df is None or fi_df.empty:
            st.warning("Feature importances could not be extracted from the loaded model.")
        else:
            with st.container(border=True):
                st.markdown("#### Top 15 Feature Importances (Trained Random Forest)")
                st.caption(
                    "Gini importances extracted directly from `models/final_model.joblib` "
                    "(29 transformed features: 9 numeric/calendar/HN + 20 one-hot article indicators)."
                )
                top_fi = fi_df.head(15).sort_values("importance", ascending=True)
                fig_fi = go.Figure(
                    go.Bar(
                        x=top_fi["importance"] * 100,
                        y=top_fi["feature"],
                        orientation="h",
                        marker={
                            "color": [
                                "#6675E8" if g == "Numeric / Calendar / HN" else "#38BDF8"
                                for g in top_fi["group"]
                            ]
                        },
                        hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>",
                    )
                )
                layout_fi = base_plotly_layout(height=440, margin={"l": 14, "r": 14, "t": 12, "b": 20})
                layout_fi["xaxis"]["title"] = "Importance (%)"
                fig_fi.update_layout(**layout_fi)
                st.plotly_chart(fig_fi, width="stretch", theme=None)

            group_share = fi_df.groupby("group", as_index=False)["importance"].sum()
            group_share["Share (%)"] = group_share["importance"] * 100
            st.dataframe(
                group_share[["group", "Share (%)"]].rename(columns={"group": "Feature Group"}).style.format({"Share (%)": "{:.2f}%"}),
                width="stretch",
                hide_index=True,
            )


def render_about(
    model: Any | None,
    coll_df: pd.DataFrame | None,
    eda_df: pd.DataFrame | None,
) -> None:
    st.markdown('<div class="section-heading" style="margin-top:0">About The Internet\'s Memory</div>', unsafe_allow_html=True)
    st.caption("CS4135 Data Science Technologies · University of Management and Technology (UMT), Lahore")

    with st.container(border=True):
        st.markdown("#### Project Objective")
        st.write(
            "**The Internet's Memory** tracks daily English Wikipedia pageviews alongside Hacker News story "
            "activity to predict whether a monitored article will experience an **attention spike within the next 7 days**. "
            "It predicts Wikipedia reading attention only — not social media virality, likes, shares, or search volume."
        )
        st.markdown("**Target Definition (`attention_spike_next_7d`):**")
        st.markdown(
            "- Prediction is made at the end of day `t` using only data available up to day `t` (UTC).\n"
            "- **Baseline:** 28-day rolling median of the article's daily views (days `t-27` to `t`).\n"
            "- **Spike Day:** A day in `t+1 … t+7` with views **≥ 3× baseline** and **≥ 2,000 views**.\n"
            "- **Label:** `1` if at least one spike day occurs in the next 7 days; otherwise `0`."
        )

    st.markdown('<div class="section-heading">Pipeline Methodology</div>', unsafe_allow_html=True)
    render_methodology_grid()

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Trained Model Pipeline")
            if model is not None and hasattr(model, "named_steps"):
                rf = model.named_steps.get("model")
                params = rf.get_params() if rf is not None else {}
                st.markdown(
                    f"- **Artifact:** `models/final_model.joblib`\n"
                    f"- **Algorithm:** `RandomForestClassifier`\n"
                    f"- **Trees (`n_estimators`):** `{params.get('n_estimators', '—')}`\n"
                    f"- **Max depth:** `{params.get('max_depth', '—')}`\n"
                    f"- **Min samples per leaf:** `{params.get('min_samples_leaf', '—')}`\n"
                    f"- **Class weight:** `{params.get('class_weight', '—')}`\n"
                    f"- **Numeric preprocessing:** `StandardScaler` (9 features)\n"
                    f"- **Categorical preprocessing:** `OneHotEncoder` (20 articles, `handle_unknown='ignore'`)"
                )
            else:
                st.info("Model pipeline details unavailable.")
    with c2:
        with st.container(border=True):
            st.markdown("#### Data Sources & Ethics")
            st.markdown(
                "- **Wikimedia Pageviews API:** Daily human traffic for 20 English Wikipedia articles.\n"
                "- **Hacker News Search API (Algolia):** Story timestamps matched by topic terms; "
                "converted into trailing 24h and 72h counts.\n"
                "- **Leakage Prevention:** Current HN scores and comment counts are excluded from model features "
                "because the API exposes present-day values rather than historical snapshots.\n"
                "- **Validation Strategy:** Time-based splits only (never random shuffling) to prevent future leakage."
            )

    if coll_df is not None or eda_df is not None:
        st.markdown('<div class="section-heading">Dataset Summaries</div>', unsafe_allow_html=True)
        if coll_df is not None:
            with st.container(border=True):
                st.markdown("#### Collection Summary (`collection_summary.csv`)")
                st.dataframe(coll_df, width="stretch", hide_index=True)
        if eda_df is not None:
            with st.container(border=True):
                st.markdown("#### EDA Summary (`eda_summary.csv`)")
                st.dataframe(eda_df, width="stretch", hide_index=True)

    c_lim, c_team = st.columns(2)
    with c_lim:
        with st.container(border=True):
            st.markdown("#### Known Limitations")
            st.markdown(
                "- Sudden real-world events often trigger spikes with no prior signal.\n"
                "- Trained on ~1 year of data across 20 selected topics; generalization to other domains is limited.\n"
                "- Hacker News counts are an incomplete proxy and exclude deleted stories.\n"
                "- Misclassified bot traffic can occasionally resemble human attention spikes.\n"
                "- Short held-out test window (22 actual spikes) introduces evaluation uncertainty."
            )
    with c_team:
        with st.container(border=True):
            st.markdown("#### Project Team")
            st.markdown(
                "- **Muhammad Hasnaat (999):** Frontend, deployment, data collection & integration pipeline\n"
                "- **Muhammad Ahmed (976):** Data collection & cleaning, FastAPI backend\n"
                "- **Hafsa Imran Butt (984):** EDA, model training, tuning & evaluation"
            )
            st.caption("Repository: github.com/Hasnaat-Dev/The-Internets-memory")


# ---------------------------------------------------------------------------
# Main app entry point
# ---------------------------------------------------------------------------


def main() -> None:
    apply_custom_css()

    # Load model & core datasets once (cached)
    model, model_error = load_model()
    wsa_df, wsa_error = load_csv("wikipedia_spike_analysis.csv", parse_dates=["date"])
    model_ready_df, _ = load_csv("model_ready_dataset.csv", parse_dates=["date"])
    hn_df, _ = load_csv("hackernews_clean.csv", parse_dates=["created_at"])
    tuned_df, _ = load_csv("tuned_model_results.csv")
    before_after_df, _ = load_csv("model_comparison_before_after.csv")
    scaling_df, _ = load_csv("scaling_comparison.csv")
    test_pred_df, _ = load_csv("test_predictions.csv", parse_dates=["date"])
    coll_df, _ = load_csv("collection_summary.csv")
    eda_df, _ = load_csv("eda_summary.csv")

    model_ok = model is not None

    # Sidebar navigation
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <div class="brand-icon">🧠</div>
                <div>
                    <strong>The Internet's Memory</strong>
                    <small>Attention intelligence</small>
                </div>
            </div>
            <div class="nav-section-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )

        active_page = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            format_func=lambda name: NAV_LABELS[name],
            label_visibility="collapsed",
        )

        dot_cls = "ok" if model_ok else "err"
        status_txt = "Model loaded · Random Forest" if model_ok else "Model unavailable"
        st.markdown(
            f'<div class="sidebar-status"><span class="status-dot {dot_cls}"></span><span>{html.escape(status_txt)}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div style="margin-top:14px; padding:0 4px; font-size:11px; color:#64748B; line-height:1.5;">
                Data: Wikimedia Pageviews &amp; Hacker News (Algolia API)<br/>
                Stack: Python · Streamlit · scikit-learn · Plotly
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Top breadcrumb bar matching React topbar
    pill_txt = "Model service online" if model_ok else "Model unavailable"
    st.markdown(
        f"""
        <div class="topbar">
            <div class="breadcrumb">Workspace &nbsp;/&nbsp; <strong>{html.escape(active_page)}</strong></div>
            <div class="topbar-right">
                <span class="project-label">CS4135 · Data Science</span>
                <span class="status-pill"><span class="status-dot {dot_cls}"></span>{html.escape(pill_txt)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Show clear error if primary analytics dataset is missing
    if active_page in ("Overview", "Attention Analytics") and (wsa_df is None or wsa_df.empty):
        st.error(wsa_error or "Historical analytics dataset is empty or missing.")
        return

    analytics = compute_analytics_summary(wsa_df) if wsa_df is not None and not wsa_df.empty else None

    if active_page == "Overview" and analytics is not None:
        render_overview(analytics, hn_df, tuned_df)
    elif active_page == "Attention Analytics" and analytics is not None and wsa_df is not None:
        render_analytics(wsa_df, analytics, hn_df)
    elif active_page == "Spike Prediction":
        render_prediction(model, model_error, model_ready_df)
    elif active_page == "Model Performance":
        render_model_performance(model, tuned_df, before_after_df, scaling_df, test_pred_df)
    elif active_page == "About the Project":
        render_about(model, coll_df, eda_df)

    # Footer matching React App.jsx
    st.markdown(
        """
        <div class="app-footer">
            <strong>The Internet's Memory</strong>
            <span>Academic Data Science Project · CS4135 · UMT Lahore</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
