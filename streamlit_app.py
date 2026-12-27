import html
from pathlib import Path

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

st.set_page_config(
    page_title="The Internet's Memory — Attention Spike Intelligence",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_PATH = PROJECT_DIR / "models" / "final_model.joblib"

# Same 20 articles supported by models/final_model.joblib and backend/main.py
ALLOWED_ARTICLES = [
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

FEATURE_COLS = [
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

FEATURE_LABELS = {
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

DAYS = [
    "0 — Monday",
    "1 — Tuesday",
    "2 — Wednesday",
    "3 — Thursday",
    "4 — Friday",
    "5 — Saturday",
    "6 — Sunday",
]

MONTHS = [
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

DEFAULT_INPUT = {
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
    ("Overview", ":material/space_dashboard:"),
    ("Attention Analytics", ":material/monitoring:"),
    ("Spike Prediction", ":material/target:"),
    ("Model Performance", ":material/insights:"),
    ("About the Project", ":material/info:"),
]

# Design tokens
THEME = {
    "bg": "#070B14",
    "sidebar": "#0B1120",
    "surface": "#0F172A",
    "surface_alt": "#131D35",
    "border": "rgba(148, 163, 184, 0.16)",
    "border_strong": "rgba(148, 163, 184, 0.28)",
    "text": "#F1F5F9",
    "text_soft": "#CBD5E1",
    "muted": "#94A3B8",
    "indigo": "#6366F1",
    "indigo_soft": "#818CF8",
    "blue": "#38BDF8",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "slate": "#64748B",
    "grid": "rgba(148, 163, 184, 0.10)",
}

# Inline Lucide-style SVG icons (1.75px stroke, no external asset dependency)
ICONS = {
    "brand": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/>'
        '<path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>'
        '<path d="M12 5v13"/><path d="M8.5 9.5h1.5"/><path d="M14 9.5h1.5"/>'
        "</svg>"
    ),
    "articles": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/>'
        "</svg>"
    ),
    "database": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/>'
        '<path d="M3 12A9 3 0 0 0 21 12"/>'
        "</svg>"
    ),
    "trending": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>'
        "</svg>"
    ),
    "check": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>'
        "</svg>"
    ),
    "layers": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
        '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
        '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
        "</svg>"
    ),
    "cpu": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
        '<path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>'
        "</svg>"
    ),
    "target": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>'
        "</svg>"
    ),
    "clock": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>'
        "</svg>"
    ),
    "activity": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>'
        "</svg>"
    ),
}

METHODOLOGY = [
    ("Data Collection", "Daily English Wikipedia pageviews and Hacker News story counts across 20 topics.", "database"),
    ("Feature Engineering", "Rolling 3d/7d averages, 28d median baseline, growth ratio, HN counts, and calendar fields.", "layers"),
    ("Machine Learning", "Tuned Random Forest pipeline with StandardScaler and OneHotEncoder.", "cpu"),
    ("Prediction Horizon", "Estimates at day t whether a spike occurs during the next 7 days.", "clock"),
]


def clean_name(name):
    return str(name).replace("_", " ")


def get_risk(prob_pct):
    # UI display bands (matches original React dashboard thresholds)
    if prob_pct >= 70:
        return "high", "High risk", THEME["rose"]
    if prob_pct >= 40:
        return "medium", "Moderate risk", THEME["amber"]
    return "low", "Low risk", THEME["emerald"]


def apply_styles():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {{
            --bg: {THEME['bg']};
            --sidebar: {THEME['sidebar']};
            --surface: {THEME['surface']};
            --surface-alt: {THEME['surface_alt']};
            --border: {THEME['border']};
            --border-strong: {THEME['border_strong']};
            --text: {THEME['text']};
            --text-soft: {THEME['text_soft']};
            --muted: {THEME['muted']};
            --indigo: {THEME['indigo']};
            --indigo-soft: {THEME['indigo_soft']};
            --blue: {THEME['blue']};
            --emerald: {THEME['emerald']};
            --amber: {THEME['amber']};
            --rose: {THEME['rose']};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--text);
        }}

        .stApp {{
            background:
                radial-gradient(ellipse 80% 45% at 15% -5%, rgba(99, 102, 241, 0.14), transparent 60%),
                radial-gradient(ellipse 60% 40% at 92% 4%, rgba(56, 189, 248, 0.08), transparent 55%),
                var(--bg);
        }}

        .block-container {{
            max-width: 1360px;
            padding: 3.6rem 2rem 2.8rem 2rem;
        }}

        #MainMenu, footer {{ visibility: hidden; }}
        header[data-testid="stHeader"] {{
            background: rgba(7, 11, 20, 0.65);
            backdrop-filter: blur(12px);
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background: var(--sidebar);
            border-right: 1px solid var(--border);
        }}
        .brand-wrap {{
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 2px 2px 18px 2px;
            margin-bottom: 14px;
            border-bottom: 1px solid var(--border);
        }}
        .brand-mark {{
            width: 38px;
            height: 38px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            background: linear-gradient(135deg, #6366F1 0%, #3B82F6 100%);
            box-shadow: 0 8px 24px -6px rgba(99, 102, 241, 0.65);
            flex-shrink: 0;
        }}
        .brand-name {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 14px;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            line-height: 1.25;
        }}
        .brand-sub {{
            font-size: 11.5px;
            color: var(--muted);
            margin-top: 2px;
        }}
        .nav-label {{
            font-size: 10.5px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #64748B;
            padding: 2px 6px 8px 6px;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 9px !important;
            padding: 0.56rem 0.78rem !important;
            font-size: 13.5px !important;
            font-weight: 500 !important;
            margin-bottom: 2px !important;
            transition: background 180ms ease, border-color 180ms ease, color 180ms ease !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="tertiary"] {{
            color: #CBD5E1 !important;
            border: 1px solid transparent !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="tertiary"]:hover {{
            background: rgba(148, 163, 184, 0.09) !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, rgba(99, 102, 241, 0.24), rgba(56, 189, 248, 0.12)) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(129, 140, 248, 0.42) !important;
            box-shadow: inset 3px 0 0 #6366F1 !important;
            font-weight: 600 !important;
        }}
        .sidebar-card {{
            margin-top: 22px;
            padding: 13px 14px;
            border-radius: 12px;
            background: var(--surface);
            border: 1px solid var(--border);
        }}
        .sidebar-status-row {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 12.5px;
            font-weight: 600;
            color: #F1F5F9;
        }}
        .sidebar-meta {{
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid var(--border);
            font-size: 11px;
            color: var(--muted);
            line-height: 1.55;
        }}
        .status-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }}
        .status-dot.ok {{ background: var(--emerald); box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2); }}
        .status-dot.err {{ background: var(--rose); box-shadow: 0 0 0 3px rgba(244, 63, 94, 0.2); }}

        /* Top breadcrumb bar */
        .topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            padding: 10px 16px;
            margin-bottom: 18px;
            border-radius: 12px;
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid var(--border);
        }}
        .breadcrumb {{
            font-size: 12.5px;
            color: var(--muted);
        }}
        .breadcrumb strong {{
            color: #F8FAFC;
            font-weight: 600;
        }}
        .topbar-right {{
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }}
        .tag-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 11.5px;
            font-weight: 500;
            color: #CBD5E1;
            background: rgba(30, 41, 59, 0.65);
            border: 1px solid var(--border);
        }}

        /* Hero card (applied via st.container(key="hero_card")) */
        .st-key-hero_card {{
            padding: 28px 30px !important;
            border-radius: 18px !important;
            background:
                radial-gradient(circle at 82% 20%, rgba(56, 189, 248, 0.16), transparent 46%),
                radial-gradient(circle at 12% 10%, rgba(99, 102, 241, 0.26), transparent 52%),
                linear-gradient(135deg, #0E162B 0%, #152147 58%, #1B2A5A 100%) !important;
            border: 1px solid rgba(129, 140, 248, 0.30) !important;
            box-shadow: 0 24px 60px -30px rgba(30, 41, 99, 0.9) !important;
            margin-bottom: 18px !important;
        }}
        .eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(99, 102, 241, 0.18);
            border: 1px solid rgba(129, 140, 248, 0.35);
            color: #C7D2FE;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 12px;
        }}
        .hero-heading {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: clamp(26px, 3.1vw, 38px);
            font-weight: 800;
            letter-spacing: -0.03em;
            line-height: 1.12;
            color: #FFFFFF;
            margin: 0 0 10px 0;
        }}
        .hero-desc {{
            font-size: 14.5px;
            line-height: 1.65;
            color: #CBD5F5;
            max-width: 52ch;
            margin: 0;
        }}
        .horizon-panel {{
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            height: 100%;
            min-height: 128px;
            padding: 14px 12px 14px 20px;
            border-left: 1px dashed rgba(165, 180, 252, 0.45);
            text-align: center;
        }}
        .horizon-num {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 50px;
            font-weight: 800;
            line-height: 1;
            letter-spacing: -0.04em;
            background: linear-gradient(180deg, #FFFFFF 0%, #A5B4FC 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .horizon-label {{
            font-size: 11.5px;
            font-weight: 500;
            color: #CBD5F5;
            margin-top: 6px;
            line-height: 1.35;
        }}

        /* KPI cards */
        .kpi-card {{
            position: relative;
            overflow: hidden;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 12px;
            transition: border-color 180ms ease, transform 180ms ease, box-shadow 180ms ease;
        }}
        .kpi-card:hover {{
            border-color: var(--border-hover, rgba(99, 102, 241, 0.45));
            box-shadow: 0 14px 30px -18px rgba(0, 0, 0, 0.8);
            transform: translateY(-1px);
        }}
        .kpi-card::before {{
            content: "";
            position: absolute;
            inset: 0 0 auto 0;
            height: 2px;
            background: var(--indigo);
        }}
        .kpi-card.slate::before {{ background: var(--slate); }}
        .kpi-card.amber::before {{ background: var(--amber); }}
        .kpi-card.emerald::before {{ background: var(--emerald); }}
        .kpi-card.blue::before {{ background: var(--blue); }}
        .kpi-card.rose::before {{ background: var(--rose); }}
        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }}
        .kpi-label {{
            font-size: 12.5px;
            font-weight: 500;
            color: var(--muted);
        }}
        .kpi-icon {{
            width: 30px;
            height: 30px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(99, 102, 241, 0.14);
            color: #A5B4FC;
        }}
        .kpi-icon.slate {{ background: rgba(100, 116, 139, 0.16); color: #CBD5E1; }}
        .kpi-icon.amber {{ background: rgba(245, 158, 11, 0.14); color: #FCD34D; }}
        .kpi-icon.emerald {{ background: rgba(16, 185, 129, 0.14); color: #6EE7B7; }}
        .kpi-icon.blue {{ background: rgba(56, 189, 248, 0.14); color: #7DD3FC; }}
        .kpi-icon.rose {{ background: rgba(244, 63, 94, 0.14); color: #FDA4AF; }}
        .kpi-value {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 30px;
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1.12;
            color: #F8FAFC;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-sub {{
            font-size: 11.5px;
            color: var(--muted);
            margin-top: 6px;
        }}

        /* Context chips strip */
        .meta-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 10px;
            margin: 6px 0 22px 0;
        }}
        .meta-item {{
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 11px 14px;
        }}
        .meta-item .k {{
            font-size: 10.5px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
        }}
        .meta-item .v {{
            font-size: 13.5px;
            font-weight: 600;
            color: #E2E8F0;
            margin-top: 3px;
            font-variant-numeric: tabular-nums;
        }}

        /* Section titles */
        .section-head {{
            margin: 22px 0 12px 0;
        }}
        .section-head.first {{
            margin-top: 2px;
        }}
        .section-title {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 20px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
        }}
        .section-desc {{
            font-size: 13px;
            color: var(--muted);
            margin: 4px 0 0 0;
        }}

        /* Card header inside st.container(border=True) */
        .panel-head {{
            margin-bottom: 6px;
        }}
        .panel-title {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 15px;
            font-weight: 700;
            color: #F1F5F9;
            margin: 0;
        }}
        .panel-sub {{
            font-size: 12.5px;
            color: var(--muted);
            margin: 3px 0 0 0;
        }}

        /* Methodology cards */
        .method-card {{
            box-sizing: border-box;
            width: 100%;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 20px;
            min-height: 168px;
            display: flex;
            flex-direction: column;
            transition: border-color 180ms ease;
        }}
        .method-card:hover {{
            border-color: rgba(99, 102, 241, 0.4);
        }}
        .method-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
        }}
        .step-badge {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            padding: 2px 9px;
            border-radius: 999px;
            background: rgba(99, 102, 241, 0.18);
            border: 1px solid rgba(129, 140, 248, 0.35);
            color: #C7D2FE;
            font-size: 11px;
            font-weight: 700;
        }}
        .method-icon {{
            color: #818CF8;
        }}
        .method-card h4 {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 14.5px;
            font-weight: 700;
            color: #F1F5F9;
            margin: 0 0 6px 0;
        }}
        .method-card p {{
            font-size: 12.5px;
            line-height: 1.55;
            color: var(--muted);
            margin: 0;
        }}

        /* Prediction verdict & risk badges */
        .verdict-pill {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 600;
            margin-top: 8px;
        }}
        .verdict-pill.spike {{
            background: rgba(244, 63, 94, 0.16);
            color: #FDA4AF;
            border: 1px solid rgba(244, 63, 94, 0.4);
        }}
        .verdict-pill.normal {{
            background: rgba(16, 185, 129, 0.14);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.36);
        }}
        .risk-tag {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 7px;
            font-size: 12px;
            font-weight: 600;
        }}
        .risk-tag.low {{ background: rgba(16, 185, 129, 0.14); color: #6EE7B7; }}
        .risk-tag.medium {{ background: rgba(245, 158, 11, 0.15); color: #FCD34D; }}
        .risk-tag.high {{ background: rgba(244, 63, 94, 0.16); color: #FDA4AF; }}

        /* Probability split bar */
        .split-bar {{
            height: 8px;
            border-radius: 999px;
            background: #1E293B;
            overflow: hidden;
            display: flex;
            margin: 8px 0 6px 0;
        }}
        .split-bar .normal {{ background: var(--emerald); height: 100%; }}
        .split-bar .spike {{ background: var(--rose); height: 100%; }}

        /* Percentile bar */
        .pct-track {{
            height: 7px;
            border-radius: 999px;
            background: #1E293B;
            overflow: hidden;
            margin: 8px 0 4px 0;
        }}
        .pct-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #6366F1, #38BDF8);
        }}

        /* Formula / target visual cards */
        .target-box {{
            box-sizing: border-box;
            width: 100%;
            background: var(--surface-alt);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px;
            text-align: center;
            min-height: 122px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }}
        .target-box .t-k {{
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--indigo-soft);
            font-weight: 600;
        }}
        .target-box .t-v {{
            font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
            font-size: 17px;
            font-weight: 700;
            color: #F8FAFC;
            margin: 6px 0 4px 0;
        }}
        .target-box .t-s {{
            font-size: 12px;
            color: var(--muted);
        }}

        /* Buttons */
        .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
            border-radius: 9px;
            font-weight: 600;
            transition: all 160ms ease;
        }}
        .stFormSubmitButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #6366F1, #4F46E5);
            border: 1px solid rgba(165, 180, 252, 0.4);
            color: #FFFFFF;
            box-shadow: 0 8px 20px -8px rgba(99, 102, 241, 0.7);
        }}
        .stFormSubmitButton > button[kind="primary"]:hover {{
            background: linear-gradient(135deg, #7477F5, #5B53EC);
            border-color: rgba(165, 180, 252, 0.65);
        }}

        /* Tabs */
        div[data-baseweb="tab-list"] {{
            gap: 6px;
            border-bottom: 1px solid var(--border);
        }}
        button[data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0;
            padding: 8px 14px;
            font-weight: 500;
            color: var(--muted);
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: #FFFFFF;
        }}

        /* Footer */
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

        /* Mobile tweaks */
        @media (max-width: 768px) {{
            .block-container {{
                padding: 3.4rem 1rem 2rem 1rem;
            }}
            .st-key-hero_card {{
                padding: 20px 18px !important;
            }}
            .horizon-panel {{
                border-left: 0;
                border-top: 1px dashed rgba(165, 180, 252, 0.4);
                padding: 14px 0 0 0;
                min-height: auto;
                margin-top: 12px;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def chart_layout(height=340, y_title=None, x_title=None, log_y=False, margin=None):
    return {
        "template": "plotly_dark",
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, system-ui, sans-serif", "color": THEME["text"], "size": 12},
        "margin": margin or {"l": 12, "r": 12, "t": 22, "b": 28},
        "hoverlabel": {
            "bgcolor": "#111A30",
            "bordercolor": "rgba(129, 140, 248, 0.45)",
            "font": {"color": "#F8FAFC", "size": 12},
        },
        "xaxis": {
            "title": x_title,
            "gridcolor": THEME["grid"],
            "zerolinecolor": THEME["grid"],
            "linecolor": "rgba(148,163,184,0.18)",
            "tickfont": {"color": THEME["muted"], "size": 11},
        },
        "yaxis": {
            "title": y_title,
            "type": "log" if log_y else "linear",
            "gridcolor": THEME["grid"],
            "zerolinecolor": THEME["grid"],
            "linecolor": "rgba(0,0,0,0)",
            "tickfont": {"color": THEME["muted"], "size": 11},
        },
    }


def section_header(title, description="", first=False):
    cls = "section-head first" if first else "section-head"
    desc_html = f'<p class="section-desc">{html.escape(description)}</p>' if description else ""
    st.markdown(f'<div class="{cls}"><h2 class="section-title">{html.escape(title)}</h2>{desc_html}</div>', unsafe_allow_html=True)


def panel_header(title, subtitle=""):
    sub_html = f'<p class="panel-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(f'<div class="panel-head"><div class="panel-title">{html.escape(title)}</div>{sub_html}</div>', unsafe_allow_html=True)


def kpi_card(label, value, sub, tone="indigo", icon="activity"):
    svg = ICONS.get(icon, ICONS["activity"])
    st.markdown(
        f'<div class="kpi-card {html.escape(tone)}">'
        f'<div class="kpi-top"><span class="kpi-label">{html.escape(label)}</span>'
        f'<span class="kpi-icon {html.escape(tone)}">{svg}</span></div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f'<div class="kpi-sub">{html.escape(str(sub))}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_methodology():
    cols = st.columns(4)
    for idx, (col, (title, text, icon_key)) in enumerate(zip(cols, METHODOLOGY), start=1):
        with col:
            st.markdown(
                f'<div class="method-card">'
                f'<div class="method-top"><span class="step-badge">0{idx}</span>'
                f'<span class="method-icon">{ICONS[icon_key]}</span></div>'
                f"<h4>{html.escape(title)}</h4>"
                f"<p>{html.escape(text)}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Cached data & model loaders (unchanged ML logic)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        return None, f"Model file not found at models/{MODEL_PATH.name}"
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as err:
        return None, str(err)


@st.cache_data(show_spinner=False)
def load_csv(filename, parse_dates=None):
    path = DATA_DIR / filename
    if not path.exists():
        return None, f"Dataset not found: data/processed/{filename}"
    try:
        return pd.read_csv(path, parse_dates=parse_dates), None
    except Exception as err:
        return None, str(err)


def summarize_spikes(df):
    valid = df.dropna(subset=["attention_spike_next_7d"])
    daily = df.groupby("date", as_index=False)["views"].sum().sort_values("date")

    spikes = (
        valid.groupby("article_title")["attention_spike_next_7d"]
        .agg(spikes="sum", labelled_days="count")
        .reset_index()
    )
    spikes["spikes"] = spikes["spikes"].astype(int)
    spikes["spike_rate_pct"] = np.where(
        spikes["labelled_days"] > 0,
        spikes["spikes"] / spikes["labelled_days"] * 100,
        0.0,
    )

    totals = (
        df.groupby("article_title")["views"]
        .agg(total_views="sum", avg_daily_views="mean", max_daily_views="max")
        .reset_index()
    )
    article_summary = (
        totals.merge(spikes, on="article_title", how="left")
        .sort_values(["spikes", "total_views"], ascending=[False, False])
        .reset_index(drop=True)
    )

    spike_cases = int(valid["attention_spike_next_7d"].sum())
    normal_cases = int((valid["attention_spike_next_7d"] == 0).sum())
    labelled = spike_cases + normal_cases
    return {
        "total_articles": int(df["article_title"].nunique()),
        "total_records": int(len(df)),
        "spike_cases": spike_cases,
        "normal_cases": normal_cases,
        "spike_rate_pct": (spike_cases / labelled * 100) if labelled else 0.0,
        "date_start": df["date"].min(),
        "date_end": df["date"].max(),
        "daily_views": daily,
        "article_summary": article_summary,
    }


def run_prediction(model, data):
    input_df = pd.DataFrame([data])[FEATURE_COLS]
    probs = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    spike_prob = float(probs[classes.index(1)])
    normal_prob = float(probs[classes.index(0)])
    pred = int(model.predict(input_df)[0])
    return {
        "article_title": data["article_title"],
        "prediction": pred,
        "result": "Attention Spike Predicted" if pred == 1 else "No Attention Spike Predicted",
        "spike_probability": round(spike_prob * 100, 2),
        "normal_probability": round(normal_prob * 100, 2),
        "model": "Random Forest",
    }


def get_feature_importances(model):
    if model is None or not hasattr(model, "named_steps"):
        return None
    pre = model.named_steps.get("preprocessor")
    rf = model.named_steps.get("model")
    if pre is None or rf is None or not hasattr(rf, "feature_importances_"):
        return None

    rows = []
    for raw_name, imp in zip(pre.get_feature_names_out(), rf.feature_importances_):
        if raw_name.startswith("num__"):
            key = raw_name.replace("num__", "", 1)
            rows.append({"feature": FEATURE_LABELS.get(key, key), "group": "Numeric / Calendar / HN", "importance": float(imp)})
        elif raw_name.startswith("cat__article_title_"):
            art = raw_name.replace("cat__article_title_", "", 1)
            rows.append({"feature": clean_name(art), "group": "Article indicator", "importance": float(imp)})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plotly chart builders
# ---------------------------------------------------------------------------

def make_sparkline(daily):
    recent = daily.tail(90)
    fig = go.Figure(
        go.Scatter(
            x=recent["date"],
            y=recent["views"],
            mode="lines",
            line={"color": "#818CF8", "width": 2.4, "shape": "spline"},
            fill="tozeroy",
            fillcolor="rgba(99, 102, 241, 0.22)",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>%{y:,.0f} views<extra></extra>",
        )
    )
    fig.update_layout(
        height=124,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 0, "r": 0, "t": 6, "b": 4},
        xaxis={"visible": False},
        yaxis={"visible": False},
        hovermode="x unified",
        hoverlabel={"bgcolor": "#0F172A", "bordercolor": "#6366F1", "font": {"color": "#F8FAFC", "size": 12}},
    )
    return fig


def make_daily_views_chart(daily, log_y=False, height=330, show_ranges=True):
    fig = go.Figure(
        go.Scatter(
            x=daily["date"],
            y=daily["views"],
            mode="lines",
            name="Daily views",
            line={"color": THEME["indigo"], "width": 2.3},
            fill="tozeroy",
            fillcolor="rgba(99, 102, 241, 0.16)",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>%{y:,.0f} total views<extra></extra>",
        )
    )
    layout = chart_layout(height=height, y_title="Daily Views", log_y=log_y)
    layout["hovermode"] = "x unified"
    if show_ranges and len(daily) > 45:
        layout["xaxis"]["rangeselector"] = {
            "bgcolor": "rgba(15, 23, 42, 0.9)",
            "activecolor": "rgba(99, 102, 241, 0.45)",
            "bordercolor": "rgba(148, 163, 184, 0.2)",
            "borderwidth": 1,
            "font": {"color": "#E2E8F0", "size": 11},
            "buttons": [
                {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
                {"count": 3, "label": "3M", "step": "month", "stepmode": "backward"},
                {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
                {"step": "all", "label": "All"},
            ],
        }
    fig.update_layout(**layout)
    return fig


def make_spikes_bar_chart(article_summary, height=370):
    ranked = article_summary.sort_values("spikes", ascending=False).copy()
    ranked["label"] = ranked["article_title"].apply(clean_name)
    top_val = int(ranked["spikes"].max()) if len(ranked) else 0
    avg_val = float(ranked["spikes"].mean()) if len(ranked) else 0.0
    colors = [
        "#6366F1" if (s == top_val and top_val > 0)
        else "#38BDF8" if s >= avg_val and s > 0
        else "#2B3A67"
        for s in ranked["spikes"]
    ]
    fig = go.Figure(
        go.Bar(
            x=ranked["label"],
            y=ranked["spikes"],
            marker={"color": colors, "line": {"color": "rgba(255,255,255,0.06)", "width": 0.6}},
            customdata=np.stack([ranked["spike_rate_pct"], ranked["total_views"]], axis=-1),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Recorded spikes: <b>%{y}</b><br>"
                "Spike rate: %{customdata[0]:.2f}%<br>"
                "Total views: %{customdata[1]:,.0f}<extra></extra>"
            ),
        )
    )
    if avg_val > 0:
        fig.add_hline(
            y=avg_val,
            line_dash="dot",
            line_color="rgba(148, 163, 184, 0.55)",
            annotation_text=f"Avg: {avg_val:.1f}",
            annotation_font={"color": "#94A3B8", "size": 11},
            annotation_position="top right",
        )
    layout = chart_layout(height=height, y_title="Recorded Spikes", margin={"l": 12, "r": 12, "t": 22, "b": 100})
    layout["xaxis"]["tickangle"] = -38
    fig.update_layout(**layout)
    return fig


def make_probability_ring(prob_pct, color):
    val = min(100.0, max(0.0, prob_pct))
    fig = go.Figure(
        go.Pie(
            values=[val, max(0.0, 100.0 - val)],
            hole=0.77,
            sort=False,
            direction="clockwise",
            rotation=0,
            marker={"colors": [color, "#1E293B"], "line": {"width": 0}},
            textinfo="none",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=215,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        showlegend=False,
        annotations=[
            {
                "text": (
                    f"<b style='font-size:30px;color:#F8FAFC'>{val:.1f}%</b>"
                    "<br><span style='font-size:11px;color:#94A3B8;letter-spacing:0.04em'>SPIKE PROBABILITY</span>"
                ),
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"family": "Plus Jakarta Sans, Inter, sans-serif"},
            }
        ],
    )
    return fig


# ---------------------------------------------------------------------------
# Page renderers
# ---------------------------------------------------------------------------

def render_overview(summary, hn_df, tuned_df):
    with st.container(key="hero_card"):
        h_left, h_mid, h_right = st.columns([2.25, 1.5, 0.72], gap="medium", vertical_alignment="center")
        with h_left:
            st.markdown(
                """
                <span class="eyebrow">CS4135 · Data Science Technologies</span>
                <h1 class="hero-heading">Online Attention Intelligence</h1>
                <p class="hero-desc">
                    Monitor historical English Wikipedia pageviews and predict emerging
                    attention spikes using rolling momentum and Hacker News activity.
                </p>
                """,
                unsafe_allow_html=True,
            )
        with h_mid:
            st.plotly_chart(make_sparkline(summary["daily_views"]), width="stretch", theme=None, config={"displayModeBar": False})
            st.caption(f"Aggregate daily pageviews · last {min(90, len(summary['daily_views']))} days")
        with h_right:
            st.markdown(
                '<div class="horizon-panel">'
                '<div class="horizon-num">7</div>'
                '<div class="horizon-label">day prediction<br>horizon</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Tracked Articles", f"{summary['total_articles']:,}", "English Wikipedia topics", "indigo", "articles")
    with k2:
        kpi_card("Historical Records", f"{summary['total_records']:,}", "Daily human pageviews", "slate", "database")
    with k3:
        kpi_card("Spike Events", f"{summary['spike_cases']:,}", f"{summary['spike_rate_pct']:.1f}% of labelled cases", "amber", "trending")
    with k4:
        kpi_card("Normal Cases", f"{summary['normal_cases']:,}", f"{100 - summary['spike_rate_pct']:.1f}% of labelled cases", "emerald", "check")

    date_span = f"{summary['date_start']:%Y-%m-%d} to {summary['date_end']:%Y-%m-%d}"
    hn_text = f"{len(hn_df):,} matched stories" if hn_df is not None else "—"
    rf_f1 = "—"
    if tuned_df is not None and "Model" in tuned_df.columns:
        rf_rows = tuned_df[tuned_df["Model"].str.contains("Random Forest", case=False, na=False)]
        if len(rf_rows):
            rf_f1 = f"F1 {float(rf_rows['F1 Score'].iloc[0]):.3f} · PR-AUC {float(rf_rows['PR-AUC'].iloc[0]):.3f}"

    st.markdown(
        f"""
        <div class="meta-grid">
            <div class="meta-item"><div class="k">Coverage Window</div><div class="v">{html.escape(date_span)}</div></div>
            <div class="meta-item"><div class="k">Hacker News Signal</div><div class="v">{html.escape(hn_text)}</div></div>
            <div class="meta-item"><div class="k">Production Model</div><div class="v">Random Forest · 500 trees</div></div>
            <div class="meta-item"><div class="k">Held-Out Test Split</div><div class="v">{html.escape(rf_f1)}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header("Attention Analytics", "Aggregate Wikipedia demand and spike frequency across all monitored topics.")
    with st.container(border=True):
        panel_header("Daily Wikipedia Pageviews", f"{len(summary['daily_views'])} days of human pageview history across {summary['total_articles']} articles.")
        st.plotly_chart(make_daily_views_chart(summary["daily_views"], height=325), width="stretch", theme=None)

    with st.container(border=True):
        panel_header("Article Attention Spike Ranking", "Sorted by recorded spike count. Indigo marks the highest-spike topic; cyan marks above-average topics.")
        st.plotly_chart(make_spikes_bar_chart(summary["article_summary"], height=370), width="stretch", theme=None)

    section_header("Methodology", "End-to-end pipeline from official APIs to 7-day spike probability.")
    render_methodology()


def render_analytics(wsa_df, hn_df):
    section_header("Attention Analytics", "Filter topics and dates, compare trends, inspect spike thresholds, and explore Hacker News coverage.", first=True)

    min_d = wsa_df["date"].min().date()
    max_d = wsa_df["date"].max().date()

    with st.container(border=True):
        panel_header("Filter Workspace", "Adjust topics, date range, and vertical axis scale across every chart below.")
        f1, f2, f3 = st.columns([2.2, 1.25, 0.65], vertical_alignment="bottom")
        with f1:
            selected = st.multiselect(
                f"Wikipedia articles ({len(ALLOWED_ARTICLES)} available)",
                ALLOWED_ARTICLES,
                default=ALLOWED_ARTICLES,
                format_func=clean_name,
            )
        with f2:
            date_range = st.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        with f3:
            log_y = st.toggle("Log scale", value=False)

    if not selected:
        st.warning("Select at least one Wikipedia article to display analytics.")
        return

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_d, max_d

    filtered = wsa_df[
        wsa_df["article_title"].isin(selected)
        & (wsa_df["date"].dt.date >= start_d)
        & (wsa_df["date"].dt.date <= end_d)
    ].copy()

    if filtered.empty:
        st.info("No records match the current filter selection.")
        return

    summary = summarize_spikes(filtered)
    daily = summary["daily_views"]
    peak = daily.loc[daily["views"].idxmax()]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi_card("Filtered Views", f"{int(daily['views'].sum()):,}", f"{len(selected)} selected topics", "indigo", "activity")
    with m2:
        kpi_card("Avg Daily Views", f"{int(daily['views'].mean()):,}", f"{len(daily)} days in window", "slate", "database")
    with m3:
        kpi_card("Peak Day Views", f"{int(peak['views']):,}", f"{peak['date']:%Y-%m-%d}", "amber", "trending")
    with m4:
        kpi_card("Spike Events", f"{summary['spike_cases']:,}", f"{summary['spike_rate_pct']:.2f}% of labelled days", "emerald", "check")

    tab_agg, tab_one, tab_tbl = st.tabs([
        ":material/stacked_line_chart: Aggregate Trends",
        ":material/query_stats: Article Deep Dive",
        ":material/table_chart: Summary & Hacker News",
    ])

    with tab_agg:
        with st.container(border=True):
            panel_header("Aggregate Daily Pageviews", "Combined traffic across the filtered articles.")
            st.plotly_chart(make_daily_views_chart(daily, log_y=log_y, height=330), width="stretch", theme=None)

        with st.container(border=True):
            panel_header("Spike Events by Article", "Ranked comparison within the selected date window.")
            st.plotly_chart(make_spikes_bar_chart(summary["article_summary"], height=365), width="stretch", theme=None)

        if len(selected) > 1:
            with st.container(border=True):
                comp_list = selected[:8]
                sub = "Showing up to 8 selected articles for visual readability." if len(selected) > 8 else "Direct comparison of daily pageview trajectories."
                panel_header("Multi-Article Comparison", sub)
                comp_df = filtered[filtered["article_title"].isin(comp_list)].copy()
                comp_df["Topic"] = comp_df["article_title"].apply(clean_name)
                palette = ["#6366F1", "#38BDF8", "#10B981", "#F59E0B", "#F43F5E", "#A78BFA", "#2DD4BF", "#FB923C"]
                fig = px.line(comp_df, x="date", y="views", color="Topic", color_discrete_sequence=palette)
                layout = chart_layout(height=380, y_title="Daily Views", log_y=log_y, margin={"l": 12, "r": 12, "t": 48, "b": 28})
                layout["hovermode"] = "x unified"
                layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#CBD5E1", "size": 11}}
                fig.update_layout(**layout)
                st.plotly_chart(fig, width="stretch", theme=None)

    with tab_one:
        topic = st.selectbox("Select an article to inspect", selected, format_func=clean_name)
        art_df = filtered[filtered["article_title"] == topic].sort_values("date").copy()
        art_df["threshold"] = np.maximum(art_df["baseline_28d"] * 3.0, 2000.0)
        valid = art_df.dropna(subset=["attention_spike_next_7d"])
        spikes = valid[valid["attention_spike_next_7d"] == 1]
        peak_art = art_df.loc[art_df["views"].idxmax()]
        rate = (len(spikes) / len(valid) * 100) if len(valid) else 0.0

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            kpi_card("Total Views", f"{int(art_df['views'].sum()):,}", clean_name(topic), "indigo", "articles")
        with a2:
            kpi_card("Median 28d Baseline", f"{art_df['baseline_28d'].median():,.0f}" if art_df["baseline_28d"].notna().any() else "—", "Rolling median traffic", "slate", "database")
        with a3:
            kpi_card("Peak Day", f"{int(peak_art['views']):,}", f"{peak_art['date']:%Y-%m-%d}", "amber", "trending")
        with a4:
            kpi_card("Spike Labels (next 7d)", f"{len(spikes)}", f"{rate:.2f}% of {len(valid)} labelled days", "rose", "target")

        with st.container(border=True):
            panel_header(f"{clean_name(topic)} — Views vs. Baseline & 3× Threshold", "Rose markers highlight days with an attention spike occurring within the following 7 days.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=art_df["date"], y=art_df["views"], name="Daily views", mode="lines", line={"color": THEME["indigo"], "width": 2.1}, fill="tozeroy", fillcolor="rgba(99, 102, 241, 0.13)"))
            if art_df["baseline_28d"].notna().any():
                fig.add_trace(go.Scatter(x=art_df["date"], y=art_df["baseline_28d"], name="28d median baseline", mode="lines", line={"color": THEME["muted"], "width": 1.6, "dash": "dot"}))
                fig.add_trace(go.Scatter(x=art_df["date"], y=art_df["threshold"], name="Spike threshold (max(3×, 2k))", mode="lines", line={"color": THEME["amber"], "width": 1.4, "dash": "dash"}))
            if not spikes.empty:
                fig.add_trace(go.Scatter(x=spikes["date"], y=spikes["views"], name="Next-7d spike label", mode="markers", marker={"color": THEME["rose"], "size": 7.5, "line": {"color": "#FFE4E6", "width": 0.9}}))
            layout = chart_layout(height=405, y_title="Daily Views", log_y=log_y, margin={"l": 12, "r": 12, "t": 48, "b": 32})
            layout["hovermode"] = "x unified"
            layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#CBD5E1", "size": 11}}
            fig.update_layout(**layout)
            st.plotly_chart(fig, width="stretch", theme=None)

        if hn_df is not None and "search_topic" in hn_df.columns:
            art_hn = hn_df[hn_df["search_topic"] == topic].copy()
            with st.container(border=True):
                panel_header(f"Hacker News Activity — {clean_name(topic)}", "Monthly count of matched HN stories. Current points and comments are excluded from ML features.")
                if art_hn.empty:
                    st.info("No matching Hacker News stories recorded for this topic.")
                else:
                    art_hn["month"] = art_hn["created_at"].dt.tz_convert("UTC").dt.strftime("%Y-%m")
                    monthly = art_hn.groupby("month", as_index=False)["story_id"].count()
                    fig_hn = go.Figure(
                        go.Bar(
                            x=monthly["month"],
                            y=monthly["story_id"],
                            marker={"color": THEME["blue"], "line": {"color": "rgba(255,255,255,0.08)", "width": 0.6}},
                            hovertemplate="<b>%{x}</b><br>%{y} HN stories<extra></extra>",
                        )
                    )
                    fig_hn.update_layout(**chart_layout(height=255, y_title="Matched Stories"))
                    st.plotly_chart(fig_hn, width="stretch", theme=None)
                    st.caption(f"Total matched stories for {clean_name(topic)}: **{len(art_hn):,}**")

    with tab_tbl:
        with st.container(border=True):
            top_l, top_r = st.columns([3, 1], vertical_alignment="center")
            with top_l:
                panel_header("Article Summary Table", "Sortable overview across the active topic and date filters.")
            tbl = summary["article_summary"].copy()
            tbl["Article"] = tbl["article_title"].apply(clean_name)
            tbl = tbl[["Article", "total_views", "avg_daily_views", "max_daily_views", "labelled_days", "spikes", "spike_rate_pct"]].rename(
                columns={
                    "total_views": "Total Views",
                    "avg_daily_views": "Avg Daily Views",
                    "max_daily_views": "Peak Day Views",
                    "labelled_days": "Labelled Days",
                    "spikes": "Spike Events",
                    "spike_rate_pct": "Spike Rate (%)",
                }
            )
            with top_r:
                st.download_button(
                    "Export CSV",
                    tbl.to_csv(index=False).encode("utf-8"),
                    "article_attention_summary.csv",
                    "text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
            st.dataframe(
                tbl,
                width="stretch",
                hide_index=True,
                column_config={
                    "Total Views": st.column_config.NumberColumn(format="%d"),
                    "Avg Daily Views": st.column_config.NumberColumn(format="%.1f"),
                    "Peak Day Views": st.column_config.NumberColumn(format="%d"),
                    "Labelled Days": st.column_config.NumberColumn(format="%d"),
                    "Spike Events": st.column_config.NumberColumn(format="%d"),
                    "Spike Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )

        if hn_df is not None and "search_topic" in hn_df.columns:
            with st.container(border=True):
                panel_header("Hacker News Story Volume by Topic", "Total matched stories collected across the 12-month window.")
                hn_counts = hn_df.groupby("search_topic", as_index=False)["story_id"].count().sort_values("story_id", ascending=False)
                hn_counts["Topic"] = hn_counts["search_topic"].apply(clean_name)
                fig_hnt = go.Figure(
                    go.Bar(
                        x=hn_counts["Topic"],
                        y=hn_counts["story_id"],
                        marker={"color": THEME["blue"]},
                        hovertemplate="<b>%{x}</b><br>%{y} HN stories<extra></extra>",
                    )
                )
                layout_hnt = chart_layout(height=330, y_title="Stories", margin={"l": 12, "r": 12, "t": 18, "b": 100})
                layout_hnt["xaxis"]["tickangle"] = -38
                fig_hnt.update_layout(**layout_hnt)
                st.plotly_chart(fig_hnt, width="stretch", theme=None)


def render_prediction(model, model_error, mr_df):
    section_header("Spike Prediction", "Estimate the probability of a Wikipedia attention spike in the next 7 days using models/final_model.joblib.", first=True)

    if model is None:
        st.error(f"Prediction service unavailable: {model_error}")
        return

    if "inputs" not in st.session_state:
        st.session_state["inputs"] = dict(DEFAULT_INPUT)
    if "pred_output" not in st.session_state:
        st.session_state["pred_output"] = None
    if "input_note" not in st.session_state:
        st.session_state["input_note"] = "Loaded with default example inputs."

    left, right = st.columns([1.58, 1.0], gap="large")

    with left:
        with st.container(border=True):
            panel_header("Load Historical Snapshot", "Quickly populate realistic values from data/processed/model_ready_dataset.csv.")
            q1, q2, q3 = st.columns([1.5, 1.0, 1.0], vertical_alignment="bottom")
            cur_art = st.session_state["inputs"]["article_title"]
            with q1:
                pick = st.selectbox("Topic", ALLOWED_ARTICLES, index=ALLOWED_ARTICLES.index(cur_art), format_func=clean_name, label_visibility="collapsed")
            with q2:
                btn_latest = st.button("Latest day", icon=":material/schedule:", width="stretch", disabled=mr_df is None)
            with q3:
                btn_spike = st.button("Real spike day", icon=":material/bolt:", width="stretch", disabled=mr_df is None)

            if mr_df is not None and (btn_latest or btn_spike):
                sub = mr_df[mr_df["article_title"] == pick].sort_values("date")
                if btn_spike:
                    spike_sub = sub[sub["attention_spike_next_7d"] == 1]
                    row = spike_sub.iloc[-1] if not spike_sub.empty else sub.iloc[-1]
                    kind = "most recent spike day" if not spike_sub.empty else "latest day (no spikes recorded)"
                else:
                    row = sub.iloc[-1]
                    kind = "latest labelled day"
                st.session_state["inputs"] = {
                    "article_title": str(row["article_title"]),
                    "views": float(row["views"]),
                    "baseline_28d": float(max(row["baseline_28d"], 1.0)),
                    "views_avg_3d": float(row["views_avg_3d"]),
                    "views_avg_7d": float(row["views_avg_7d"]),
                    "views_growth_ratio": float(round(row["views_growth_ratio"], 4)),
                    "day_of_week": int(row["day_of_week"]),
                    "month": int(row["month"]),
                    "hn_stories_24h": int(row["hn_stories_24h"]),
                    "hn_stories_72h": int(row["hn_stories_72h"]),
                }
                actual = "Spike (1)" if int(row["attention_spike_next_7d"]) == 1 else "No Spike (0)"
                st.session_state["input_note"] = f"Loaded {clean_name(pick)} — {kind} ({row['date']:%Y-%m-%d}, actual label: {actual})."
                st.session_state["pred_output"] = None
                st.rerun()

            st.caption(st.session_state["input_note"])

        cur = st.session_state["inputs"]
        with st.container(border=True):
            panel_header("Model Input Features", "All 10 features required by the trained Random Forest pipeline.")
            with st.form("pred_form"):
                article = st.selectbox(
                    "Wikipedia article",
                    ALLOWED_ARTICLES,
                    index=ALLOWED_ARTICLES.index(cur["article_title"]),
                    format_func=clean_name,
                )

                st.caption("PAGEVIEW SIGNALS & MOMENTUM")
                c1, c2 = st.columns(2)
                with c1:
                    views = st.number_input("Previous day views", min_value=0.0, value=float(cur["views"]), step=100.0, format="%.0f")
                    avg_3d = st.number_input("3-day average views", min_value=0.0, value=float(cur["views_avg_3d"]), step=100.0, format="%.2f")
                    ratio = st.number_input("Views growth ratio", min_value=0.0, value=float(cur["views_growth_ratio"]), step=0.05, format="%.4f", help="Typically previous day views divided by 28-day median baseline.")
                with c2:
                    baseline = st.number_input("28-day median baseline", min_value=1.0, value=max(1.0, float(cur["baseline_28d"])), step=100.0, format="%.2f", help="Must be greater than 0.")
                    avg_7d = st.number_input("7-day average views", min_value=0.0, value=float(cur["views_avg_7d"]), step=100.0, format="%.2f")
                    auto_ratio = st.checkbox("Auto-compute ratio (views ÷ baseline)", value=False)

                st.caption("HACKER NEWS ACTIVITY & CALENDAR CONTEXT")
                h1, h2 = st.columns(2)
                with h1:
                    hn24 = st.number_input("Hacker News stories (24h)", min_value=0, value=int(cur["hn_stories_24h"]), step=1)
                    dow = st.selectbox("Day of week (0–6)", list(range(7)), index=int(cur["day_of_week"]), format_func=lambda i: DAYS[i])
                with h2:
                    hn72 = st.number_input("Hacker News stories (72h)", min_value=0, value=int(cur["hn_stories_72h"]), step=1)
                    month = st.selectbox("Month (1–12)", list(range(1, 13)), index=int(cur["month"]) - 1, format_func=lambda m: MONTHS[m - 1])

                st.write("")
                submitted = st.form_submit_button("Generate Prediction", type="primary", icon=":material/auto_graph:", width="stretch")

            if submitted:
                if hn24 > hn72:
                    st.warning("24h Hacker News count exceeds the 72h count — double-check your inputs if unintended.")
                payload = {
                    "article_title": article,
                    "views": float(views),
                    "baseline_28d": float(baseline),
                    "views_avg_3d": float(avg_3d),
                    "views_avg_7d": float(avg_7d),
                    "views_growth_ratio": float(views / baseline) if auto_ratio else float(ratio),
                    "day_of_week": int(dow),
                    "month": int(month),
                    "hn_stories_24h": int(hn24),
                    "hn_stories_72h": int(hn72),
                }
                st.session_state["inputs"] = payload
                try:
                    with st.spinner("Running Random Forest pipeline…"):
                        st.session_state["pred_output"] = (run_prediction(model, payload), payload)
                except Exception as err:
                    st.session_state["pred_output"] = None
                    st.error(f"Prediction failed: {err}")

    with right:
        with st.container(border=True):
            panel_header("Prediction Result", "Real-time output from the trained classifier.")
            stored = st.session_state["pred_output"]
            if not stored:
                st.markdown(
                    f"""
                    <div style="padding: 58px 16px; text-align: center;">
                        <div style="width:46px; height:46px; border-radius:12px; margin:0 auto 14px auto;
                                    display:flex; align-items:center; justify-content:center;
                                    background:rgba(99,102,241,0.14); color:#818CF8;">
                            {ICONS['target']}
                        </div>
                        <div style="font-size:14px; font-weight:600; color:#E2E8F0;">Ready to forecast</div>
                        <div style="font-size:12.5px; color:#94A3B8; margin-top:6px; line-height:1.55;">
                            Adjust the features or load a historical snapshot, then click
                            <strong>Generate Prediction</strong>.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                res, inp = stored
                prob = res["spike_probability"]
                norm_prob = res["normal_probability"]
                risk_cls, risk_label, risk_color = get_risk(prob)
                v_cls = "spike" if res["prediction"] == 1 else "normal"

                st.markdown(
                    f'<div style="text-align:center; margin-top:4px;">'
                    f'<div style="font-size:13px; color:#94A3B8;">{html.escape(clean_name(res["article_title"]))}</div>'
                    f'<span class="verdict-pill {v_cls}">{html.escape(res["result"])}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(make_probability_ring(prob, risk_color), width="stretch", theme=None, config={"displayModeBar": False})

                st.markdown(
                    f'<div style="text-align:center; margin-top:-6px;">'
                    f'<span class="risk-tag {risk_cls}">{html.escape(risk_label)}</span>'
                    f'<div style="font-size:11px; color:#94A3B8; margin-top:8px; line-height:1.45;">'
                    f"UI risk bands: low &lt; 40%, moderate 40–69%, high ≥ 70%.</div></div>",
                    unsafe_allow_html=True,
                )

                st.divider()
                st.markdown("**Class Probability Breakdown**")
                st.markdown(
                    f'<div class="split-bar">'
                    f'<div class="normal" style="width:{max(0.0, min(100.0, norm_prob))}%"></div>'
                    f'<div class="spike" style="width:{max(0.0, min(100.0, prob))}%"></div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                p1, p2 = st.columns(2)
                p1.metric("No Spike (0)", f"{norm_prob:.2f}%")
                p2.metric("Spike (1)", f"{prob:.2f}%")

                st.divider()
                st.markdown("**Input Signal Summary**")
                st.write(f"- **Views / baseline:** {inp['views']:,.0f} vs {inp['baseline_28d']:,.0f} (`{inp['views_growth_ratio']:.2f}×`)")
                st.write(f"- **3d / 7d rolling avg:** {inp['views_avg_3d']:,.0f} / {inp['views_avg_7d']:,.0f}")
                st.write(f"- **HN stories (24h / 72h):** {inp['hn_stories_24h']} / {inp['hn_stories_72h']}")

                if mr_df is not None:
                    hist = mr_df[mr_df["article_title"] == inp["article_title"]]
                    if not hist.empty:
                        pct = float((hist["views"] <= inp["views"]).mean() * 100)
                        med = float(hist["views"].median())
                        st.markdown(
                            f'<div style="margin-top:12px; padding:12px; border-radius:10px; '
                            f'background:#131D35; border:1px solid rgba(148,163,184,0.16);">'
                            f'<div style="display:flex; justify-content:space-between; font-size:12px;">'
                            f'<span style="color:#94A3B8;">Historical view percentile</span>'
                            f'<strong style="color:#F8FAFC;">{pct:.0f}th</strong></div>'
                            f'<div class="pct-track"><div class="pct-fill" style="width:{pct:.1f}%"></div></div>'
                            f'<div style="font-size:11px; color:#94A3B8;">'
                            f'Median for {html.escape(clean_name(inp["article_title"]))}: {med:,.0f} views/day'
                            f"</div></div>",
                            unsafe_allow_html=True,
                        )


def render_model_performance(model, tuned_df, ba_df, scaling_df, test_df):
    section_header("Model Performance", "Evaluation results from the chronological test split and saved experiment artifacts in data/processed/.", first=True)

    if test_df is not None and not test_df.empty:
        y_true = test_df["attention_spike_next_7d"].astype(int)
        y_pred = test_df["predicted_spike"].astype(int)
        y_prob = test_df["spike_probability"].astype(float)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Test Precision", f"{precision_score(y_true, y_pred, zero_division=0):.3f}", "7 / 15 predicted spikes true", "indigo", "target")
        with c2:
            kpi_card("Test Recall", f"{recall_score(y_true, y_pred, zero_division=0):.3f}", "7 / 22 actual spikes caught", "amber", "trending")
        with c3:
            kpi_card("Test F1 Score", f"{f1_score(y_true, y_pred, zero_division=0):.3f}", "Precision–recall balance", "emerald", "check")
        with c4:
            kpi_card("Test PR-AUC", f"{average_precision_score(y_true, y_prob):.3f}", f"{len(test_df):,} held-out rows", "blue", "database")

    tab_cmp, tab_test, tab_fi = st.tabs([
        ":material/compare_arrows: Model Comparison",
        ":material/biotech: Test Set Diagnostics",
        ":material/bar_chart: Feature Importances",
    ])

    with tab_cmp:
        if tuned_df is not None:
            with st.container(border=True):
                panel_header("Tuned Model Comparison", "Evaluated on the chronological held-out test set using time-based CV.")
                long_df = tuned_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
                fig = px.bar(long_df, x="Metric", y="Score", color="Model", barmode="group", color_discrete_sequence=["#475569", "#6366F1", "#38BDF8"])
                layout = chart_layout(height=370, y_title="Score", margin={"l": 12, "r": 12, "t": 48, "b": 30})
                layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#CBD5E1"}}
                fig.update_layout(**layout)
                st.plotly_chart(fig, width="stretch", theme=None)
                st.dataframe(
                    tuned_df,
                    width="stretch",
                    hide_index=True,
                    column_config={c: st.column_config.NumberColumn(format="%.4f") for c in tuned_df.columns if c != "Model"},
                )

        col1, col2 = st.columns(2)
        with col1:
            if ba_df is not None:
                with st.container(border=True):
                    panel_header("F1 Score: Before vs. After Tuning", "Impact of hyperparameter tuning with time-based folds.")
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name="Before", x=ba_df["Model"], y=ba_df["F1 Score_Before"], marker={"color": "#475569"}))
                    fig.add_trace(go.Bar(name="After", x=ba_df["Model"], y=ba_df["F1 Score_After"], marker={"color": THEME["indigo"]}))
                    layout = chart_layout(height=320, y_title="F1 Score", margin={"l": 12, "r": 12, "t": 48, "b": 30})
                    layout["barmode"] = "group"
                    layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#CBD5E1"}}
                    fig.update_layout(**layout)
                    st.plotly_chart(fig, width="stretch", theme=None)
        with col2:
            if scaling_df is not None:
                with st.container(border=True):
                    panel_header("Feature Scaling Impact", "Cross-validation and test PR-AUC with vs. without scaling.")
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name="CV PR-AUC", x=scaling_df["Approach"], y=scaling_df["CV PR-AUC"], marker={"color": THEME["blue"]}))
                    fig.add_trace(go.Bar(name="Test PR-AUC", x=scaling_df["Approach"], y=scaling_df["Test PR-AUC"], marker={"color": THEME["indigo_soft"]}))
                    layout = chart_layout(height=320, y_title="PR-AUC", margin={"l": 12, "r": 12, "t": 48, "b": 30})
                    layout["barmode"] = "group"
                    layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#CBD5E1"}}
                    fig.update_layout(**layout)
                    st.plotly_chart(fig, width="stretch", theme=None)

        st.info("Random Forest was deployed because it achieved the highest test Precision (0.467) and F1 score (0.378) while matching Gradient Boosting on PR-AUC (0.276 vs 0.279).")

    with tab_test:
        if test_df is None or test_df.empty:
            st.warning("test_predictions.csv not found.")
        else:
            y_true = test_df["attention_spike_next_7d"].astype(int)
            y_pred = test_df["predicted_spike"].astype(int)
            y_prob = test_df["spike_probability"].astype(float)

            d1, d2 = st.columns(2)
            with d1:
                with st.container(border=True):
                    panel_header("Confusion Matrix", "Held-out test window (1,320 observations).")
                    cm = confusion_matrix(y_true, y_pred)
                    total = int(cm.sum())
                    x_labels = ["Pred: No Spike", "Pred: Spike"]
                    y_labels = ["Actual: No Spike", "Actual: Spike"]
                    cell_names = [["TN", "FP"], ["FN", "TP"]]
                    fig_cm = go.Figure(
                        go.Heatmap(
                            z=cm.tolist(),
                            x=x_labels,
                            y=y_labels,
                            colorscale=[[0.0, "#131D35"], [0.15, "#25336B"], [1.0, "#6366F1"]],
                            showscale=False,
                            xgap=4,
                            ygap=4,
                            hovertemplate="<b>%{y}</b><br>%{x}: %{z:,} rows<extra></extra>",
                        )
                    )
                    for r in range(2):
                        for c in range(2):
                            val = int(cm[r, c])
                            pct = (val / total * 100) if total else 0.0
                            fig_cm.add_annotation(
                                x=x_labels[c],
                                y=y_labels[r],
                                text=f"<b>{cell_names[r][c]}: {val:,}</b><br>({pct:.1f}%)",
                                showarrow=False,
                                font={"size": 14, "color": "#F8FAFC", "family": "Inter, system-ui, sans-serif"},
                            )
                    fig_cm.update_layout(
                        template="plotly_dark",
                        height=340,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        margin={"l": 16, "r": 16, "t": 20, "b": 28},
                        xaxis={"type": "category", "side": "bottom", "tickfont": {"color": "#CBD5E1", "size": 12}},
                        yaxis={"type": "category", "autorange": "reversed", "tickfont": {"color": "#CBD5E1", "size": 12}},
                        hoverlabel={"bgcolor": "#111A30", "bordercolor": "#6366F1", "font": {"color": "#F8FAFC"}},
                    )
                    st.plotly_chart(fig_cm, width="stretch", theme=None)
            with d2:
                with st.container(border=True):
                    panel_header("Precision–Recall Curve", "Key evaluation curve for imbalanced spike prediction.")
                    prec_v, rec_v, _ = precision_recall_curve(y_true, y_prob)
                    base_rate = float(y_true.mean())
                    fig_pr = go.Figure()
                    fig_pr.add_trace(go.Scatter(x=rec_v, y=prec_v, mode="lines", name=f"Random Forest ({average_precision_score(y_true, y_prob):.3f})", line={"color": THEME["indigo"], "width": 2.4}, fill="tozeroy", fillcolor="rgba(99, 102, 241, 0.14)"))
                    fig_pr.add_trace(go.Scatter(x=[0, 1], y=[base_rate, base_rate], mode="lines", name=f"Random baseline ({base_rate:.3f})", line={"color": THEME["muted"], "width": 1.4, "dash": "dash"}))
                    layout_pr = chart_layout(height=340, y_title="Precision", x_title="Recall", margin={"l": 12, "r": 12, "t": 48, "b": 32})
                    layout_pr["yaxis"]["range"] = [0, 1.02]
                    layout_pr["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#CBD5E1"}}
                    fig_pr.update_layout(**layout_pr)
                    st.plotly_chart(fig_pr, width="stretch", theme=None)

            with st.container(border=True):
                e_l, e_r = st.columns([3, 1], vertical_alignment="center")
                with e_l:
                    panel_header("Test Predictions Explorer", "Inspect predicted probabilities against ground-truth outcomes.")
                with e_r:
                    st.download_button(
                        "Export CSV",
                        test_df.to_csv(index=False).encode("utf-8"),
                        "test_predictions.csv",
                        "text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )
                only_spikes = st.checkbox("Show only actual or predicted spike rows", value=True)
                rows = test_df.copy()
                if only_spikes:
                    rows = rows[(rows["attention_spike_next_7d"] == 1) | (rows["predicted_spike"] == 1)]
                rows = rows.sort_values("spike_probability", ascending=False)
                rows["Article"] = rows["article_title"].apply(clean_name)
                rows["Date"] = rows["date"].dt.strftime("%Y-%m-%d")
                rows["Prob (%)"] = rows["spike_probability"] * 100
                st.dataframe(
                    rows[["Date", "Article", "attention_spike_next_7d", "predicted_spike", "Prob (%)"]].rename(
                        columns={"attention_spike_next_7d": "Actual", "predicted_spike": "Predicted"}
                    ),
                    width="stretch",
                    hide_index=True,
                    column_config={"Prob (%)": st.column_config.NumberColumn(format="%.2f%%")},
                )

    with tab_fi:
        fi = get_feature_importances(model)
        if fi is None or fi.empty:
            st.warning("Could not extract feature importances from the loaded model.")
        else:
            with st.container(border=True):
                panel_header("Top 15 Feature Importances", "Extracted directly from the deployed Random Forest (29 transformed features).")
                top = fi.head(15).sort_values("importance", ascending=True)
                fig_fi = go.Figure(
                    go.Bar(
                        x=top["importance"] * 100,
                        y=top["feature"],
                        orientation="h",
                        marker={"color": [THEME["indigo"] if g != "Article indicator" else THEME["blue"] for g in top["group"]]},
                        hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<extra></extra>",
                    )
                )
                layout_fi = chart_layout(height=450, x_title="Importance (%)", margin={"l": 14, "r": 14, "t": 14, "b": 28})
                fig_fi.update_layout(**layout_fi)
                st.plotly_chart(fig_fi, width="stretch", theme=None)

            grouped = fi.groupby("group", as_index=False)["importance"].sum()
            grouped["Share (%)"] = grouped["importance"] * 100
            st.dataframe(
                grouped[["group", "Share (%)"]].rename(columns={"group": "Feature Group"}),
                width="stretch",
                hide_index=True,
                column_config={"Share (%)": st.column_config.NumberColumn(format="%.2f%%")},
            )


def render_about(model, coll_df, eda_df):
    section_header("About The Internet's Memory", "CS4135 Data Science Technologies — University of Management and Technology (UMT), Lahore.", first=True)

    with st.container(border=True):
        panel_header("Project Objective", "Predicting short-term Wikipedia reading attention spikes without data leakage.")
        st.write(
            "This project monitors daily English Wikipedia pageviews alongside Hacker News story counts to "
            "estimate whether a tracked article will experience an **attention spike within the next 7 days**. "
            "It predicts Wikipedia reading attention only — not social media virality, likes, shares, or search volume."
        )
        t1, t2, t3 = st.columns(3, gap="medium")
        with t1:
            st.markdown('<div class="target-box"><div class="t-k">Step 1 · Baseline</div><div class="t-v">28-Day Median</div><div class="t-s">Rolling median views from day t−27 to day t (UTC)</div></div>', unsafe_allow_html=True)
        with t2:
            st.markdown('<div class="target-box"><div class="t-k">Step 2 · Spike Day</div><div class="t-v">≥ 3× &amp; ≥ 2,000</div><div class="t-s">Views in t+1…t+7 at least 3× baseline and 2,000+ views</div></div>', unsafe_allow_html=True)
        with t3:
            st.markdown('<div class="target-box"><div class="t-k">Step 3 · Target</div><div class="t-v">Binary Label (0/1)</div><div class="t-s">1 if any spike day occurs in the next 7 days, else 0</div></div>', unsafe_allow_html=True)
        st.write("")

    section_header("Methodology")
    render_methodology()
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            panel_header("Model Architecture", "Inspected dynamically from models/final_model.joblib.")
            if model is not None and hasattr(model, "named_steps"):
                p = model.named_steps["model"].get_params()
                st.markdown(
                    f"- **Artifact:** `models/final_model.joblib`\n"
                    f"- **Algorithm:** `RandomForestClassifier`\n"
                    f"- **Trees (`n_estimators`):** `{p.get('n_estimators')}`\n"
                    f"- **Max depth:** `{p.get('max_depth')}` | **Min samples leaf:** `{p.get('min_samples_leaf')}`\n"
                    f"- **Class weight:** `{p.get('class_weight')}`\n"
                    f"- **Preprocessing:** `StandardScaler` (9 features) + `OneHotEncoder` (20 articles)"
                )
            else:
                st.info("Model pipeline details unavailable.")
    with c2:
        with st.container(border=True):
            panel_header("Data Sources & Ethics", "Official public APIs only; strict temporal validation.")
            st.markdown(
                "- **Wikimedia Pageviews API:** Daily human traffic for 20 English Wikipedia articles.\n"
                "- **Hacker News Search API (Algolia):** Story timestamps converted into 24h and 72h counts.\n"
                "- **Leakage Prevention:** Current HN points and comment counts are excluded from model features.\n"
                "- **Temporal Splitting:** Chronological train/val/test splits — never randomly shuffled."
            )

    if coll_df is not None or eda_df is not None:
        section_header("Dataset Summaries")
        if coll_df is not None:
            with st.container(border=True):
                panel_header("Collection Summary", "data/processed/collection_summary.csv")
                st.dataframe(coll_df, width="stretch", hide_index=True)
        if eda_df is not None:
            with st.container(border=True):
                panel_header("EDA Summary", "data/processed/eda_summary.csv")
                st.dataframe(eda_df, width="stretch", hide_index=True)

    c_lim, c_team = st.columns(2)
    with c_lim:
        with st.container(border=True):
            panel_header("Known Limitations")
            st.markdown(
                "- Sudden real-world events often trigger spikes with no prior signal.\n"
                "- Dataset spans ~1 year across 20 selected topics, limiting generalization.\n"
                "- Hacker News counts are an incomplete proxy and miss deleted stories.\n"
                "- Bot traffic misclassified as human can create false spikes.\n"
                "- Short test window (22 actual spikes) introduces metric uncertainty."
            )
    with c_team:
        with st.container(border=True):
            panel_header("Project Team")
            st.markdown(
                "- **Muhammad Hasnaat (999):** Frontend, deployment, data collection & integration pipeline\n"
                "- **Muhammad Ahmed (976):** Data collection, cleaning, FastAPI backend\n"
                "- **Hafsa Imran Butt (984):** EDA, model training, tuning & evaluation"
            )
            st.caption("Repository: github.com/Hasnaat-Dev/The-Internets-memory")


def main():
    apply_styles()

    model, model_err = load_model()
    wsa_df, wsa_err = load_csv("wikipedia_spike_analysis.csv", parse_dates=["date"])
    mr_df, _ = load_csv("model_ready_dataset.csv", parse_dates=["date"])
    hn_df, _ = load_csv("hackernews_clean.csv", parse_dates=["created_at"])
    tuned_df, _ = load_csv("tuned_model_results.csv")
    ba_df, _ = load_csv("model_comparison_before_after.csv")
    scaling_df, _ = load_csv("scaling_comparison.csv")
    test_df, _ = load_csv("test_predictions.csv", parse_dates=["date"])
    coll_df, _ = load_csv("collection_summary.csv")
    eda_df, _ = load_csv("eda_summary.csv")

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"

    model_ok = model is not None
    dot_cls = "ok" if model_ok else "err"
    status_label = "Random Forest Online" if model_ok else "Model Unavailable"

    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand-wrap">
                <div class="brand-mark">{ICONS['brand']}</div>
                <div>
                    <div class="brand-name">The Internet's Memory</div>
                    <div class="brand-sub">Attention Spike Intelligence</div>
                </div>
            </div>
            <div class="nav-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )

        for label, icon in NAV_ITEMS:
            is_active = st.session_state["active_page"] == label
            if st.button(
                label,
                icon=icon,
                type="primary" if is_active else "tertiary",
                width="stretch",
                key=f"nav_{label}",
            ):
                if not is_active:
                    st.session_state["active_page"] = label
                    st.rerun()

        n_art = int(wsa_df["article_title"].nunique()) if wsa_df is not None else 0
        n_rows = len(wsa_df) if wsa_df is not None else 0
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-status-row">
                    <span class="status-dot {dot_cls}"></span>
                    <span>{html.escape(status_label)}</span>
                </div>
                <div class="sidebar-meta">
                    {n_art} Wikipedia topics · {n_rows:,} records<br>
                    Wikimedia &amp; Hacker News APIs<br>
                    CS4135 · UMT Lahore
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_page = st.session_state["active_page"]

    # Top context bar
    st.markdown(
        f"""
        <div class="topbar">
            <div class="breadcrumb">Workspace &nbsp;/&nbsp; <strong>{html.escape(active_page)}</strong></div>
            <div class="topbar-right">
                <span class="tag-pill">CS4135 · Data Science</span>
                <span class="tag-pill"><span class="status-dot {dot_cls}"></span>{html.escape(status_label)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if active_page in ("Overview", "Attention Analytics") and (wsa_df is None or wsa_df.empty):
        st.error(wsa_err or "Analytics dataset is missing or empty.")
        return

    if active_page == "Overview":
        render_overview(summarize_spikes(wsa_df), hn_df, tuned_df)
    elif active_page == "Attention Analytics":
        render_analytics(wsa_df, hn_df)
    elif active_page == "Spike Prediction":
        render_prediction(model, model_err, mr_df)
    elif active_page == "Model Performance":
        render_model_performance(model, tuned_df, ba_df, scaling_df, test_df)
    elif active_page == "About the Project":
        render_about(model, coll_df, eda_df)

    st.markdown(
        """
        <div class="app-footer">
            <span><strong>The Internet's Memory</strong> — Wikipedia Attention Spike Prediction Engine</span>
            <span>CS4135 Data Science Technologies · UMT Lahore</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
