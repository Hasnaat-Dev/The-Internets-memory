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
    page_title="The Internet's Memory — Wikipedia readership",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="auto",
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
    "views": "Forecast day views",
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

THEME = {
    "text": "#192d30", "text_soft": "#35494b", "muted": "#586c6e",
    "primary": "#107564", "secondary": "#448b7b", "blue": "#426c9b",
    "emerald": "#147158", "amber": "#ac5a17", "rose": "#ba4938",
    "slate": "#627479", "grid": "#e6ecea",
}

METHODOLOGY = [
    ("Data Collection", "Daily English Wikipedia pageviews and Hacker News story counts across 20 topics."),
    ("Feature Engineering", "Rolling 3d/7d averages, 28d median baseline, growth ratio, HN counts, and calendar fields."),
    ("Machine Learning", "Tuned Random Forest pipeline with StandardScaler and OneHotEncoder."),
    ("Prediction Horizon", "Estimates at day t whether a spike occurs during the next 7 days."),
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
    st.markdown("""
    <style>
    :root{--ink:#192d30;--muted:#586c6e;--rule:#dce4e1;--green:#106958}
    .stApp{font-family:"Segoe UI",Arial,sans-serif;color:var(--ink);background:#f7f9f8}
    [data-testid="stHeader"]{background:#f7f9f8;height:2.75rem}
    .stMainBlockContainer{padding:3.1rem clamp(1.2rem,3.4vw,4.5rem) 3rem;max-width:1580px}
    [data-testid="stSidebar"]{background:white;border-right:1px solid var(--rule)}
    [data-testid="stSidebarUserContent"]{padding-top:1.3rem}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.32rem}
    [data-testid="stSidebar"] button[kind]{text-align:left;justify-content:flex-start;border:0;background:transparent;color:#46595b;padding:.72rem .9rem;border-radius:7px}
    [data-testid="stSidebar"] button[kind] p{font-size:.94rem;font-weight:500}
    [data-testid="stSidebar"] button[kind]:hover{background:#f4f7f6}
    [data-testid="stSidebar"] button[kind="primary"]{background:#e5f2ec;color:#0c6655}
    [data-testid="stSidebar"] button[kind="primary"] p{font-weight:650}
    .identity{display:flex;gap:12px;align-items:center;margin:0 4px 35px}
    .identity svg{width:40px;flex:none}
    .identity strong{font:600 22px/1.02 Georgia,serif;letter-spacing:-.85px;color:var(--ink)}
    .nav-label,.overline,.step-badge,.t-k{font:600 11px/1.5 "Segoe UI",sans-serif;letter-spacing:1.35px;text-transform:uppercase;color:var(--muted)}
    .nav-label{margin:0 14px 8px}
    .sidebar-card{margin:30px 12px 0;border-top:1px solid var(--rule);padding-top:20px}
    .sidebar-status-row{display:flex;align-items:center;gap:9px;font-size:14px;font-weight:600}
    .status-dot{width:8px;height:8px;border-radius:50%;background:#26845d}
    .status-dot.err{background:#bb4735}
    .sidebar-meta,.panel-sub,.kpi-sub,.t-s,.method-card p,.app-footer,.ranking-note{font-size:13px!important;color:var(--muted);line-height:1.5;margin:4px 0 0}
    .sidebar-meta{margin-top:9px;line-height:1.8}
    .section-head{margin:14px 0 3px}
    .section-head.first{margin:0 0 9px}
    .section-title,.overview h1{font:500 28px/1.15 Georgia,serif!important;letter-spacing:-.75px!important;padding:0!important;margin:0!important}
    .first .section-title,.overview h1{font-size:clamp(32px,3.2vw,48px)!important;letter-spacing:-1.5px!important}
    .section-desc,.overview p{font-size:15px!important;color:var(--muted);margin:8px 0 0}
    .overview{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:14px;margin-bottom:10px}
    .period{font-size:14px;color:#43595b;display:flex;gap:9px;align-items:center}
    .period svg{width:17px}
    .stMain [data-testid="stLayoutWrapper"]>.stVerticalBlock,.stMain [data-testid="stForm"]{
        background:white;border-color:var(--rule)!important;border-radius:10px;padding:20px}
    .stMain [data-testid="stForm"]{padding:8px 0 0}
    .stMain .st-key-trend_panel .panel-head{margin-bottom:14px}
    .stMain .st-key-rank_panel .ranking{gap:22px;margin:18px 0 22px}
    .stMain .stats{margin-bottom:18px}
    [data-testid="stSidebar"] .stButton button>div,
    [data-testid="stSidebar"] .stButton button>div>span{justify-content:flex-start;width:100%}
    [data-testid="stSidebar"] .nav-label{margin-bottom:15px}
    @media(min-width:769px) and (max-width:1120px){
        .stMain .stHorizontalBlock{flex-wrap:wrap;gap:16px}
        .stMain .stHorizontalBlock>.stColumn{min-width:min(100%,180px);flex:1 1 180px}
        .stMain .stHorizontalBlock>.stColumn:has(.stPlotlyChart,.st-key-rank_panel,.stForm,.stMultiSelect,.stDateInput,.stSelectbox,.stLayoutWrapper){min-width:100%}
        .stMain .stHorizontalBlock>.stColumn:has(.st-key-trend_panel){min-width:100%}
    }
    .panel-title,.method-card h4,.t-v{font:600 18px/1.35 "Segoe UI",sans-serif;letter-spacing:-.4px;padding:0;margin:0}
    .stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid var(--rule);border-radius:10px;background:white;padding:21px 0;margin-bottom:6px}
    .stats>div{padding:0 clamp(12px,1.6vw,28px);border-left:1px solid var(--rule)}
    .stats>div:first-child{border:none}
    .kpi-card,.target-box,.method-card{border-top:1px solid var(--rule);padding:14px 0 8px}
    .kpi-label{color:#44595b;font-size:14px;font-weight:500}
    .kpi-value{font-size:clamp(24px,2.2vw,36px);line-height:1.25;font-weight:600;letter-spacing:-1.1px;font-variant-numeric:tabular-nums;margin:5px 0}
    .ranking{display:grid;gap:13px;margin:4px 0 8px}
    .rank-name{display:flex;justify-content:space-between;font-size:14px;gap:8px;margin-bottom:5px}
    .track,.split-bar,.pct-track{background:#edf1ef;height:6px;overflow:hidden;border-radius:3px;display:flex}
    .track span,.pct-fill,.split-bar .normal{background:#328875}
    .split-bar .spike{background:#bf6530}
    .step-badge,.t-k{color:var(--green);display:block;margin-bottom:9px}
    .verdict-pill,.risk-tag{display:block;font-weight:600;margin-top:6px}
    .risk-tag.high{color:#a33a2c}.risk-tag.medium{color:#985114}.risk-tag.low{color:var(--green)}
    .app-footer{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;padding-top:16px;border-top:1px solid var(--rule);margin-top:25px}
    @media(max-width:950px){.stats{grid-template-columns:1fr 1fr;row-gap:20px}.stats>div:nth-child(3){border:0}.stMainBlockContainer{padding-top:4rem}}
    @media(max-width:600px){.kpi-value{font-size:23px}.stats{padding:16px 0}.kpi-sub{font-size:12px!important}.period{font-size:13px}.overview h1{font-size:34px!important}}
    </style>
    """, unsafe_allow_html=True)


def chart_layout(height=340, y_title=None, x_title=None, log_y=False, margin=None):
    return {
        "template": "plotly_white",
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


def metric_html(label, value, sub):
    return (
        f'<div><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div></div>'
    )


def kpi_card(label, value, sub):
    st.markdown(f'<div class="kpi-card">{metric_html(label, value, sub)}</div>', unsafe_allow_html=True)


def render_methodology():
    for idx, (col, (title, text)) in enumerate(zip(st.columns(4), METHODOLOGY), start=1):
        col.markdown(
            f'<div class="method-card"><span class="step-badge">Step {idx}</span>'
            f'<h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>',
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

def make_daily_views_chart(daily, log_y=False, height=330, show_ranges=True):
    fig = go.Figure(
        go.Scatter(
            x=daily["date"],
            y=daily["views"],
            mode="lines",
            name="Daily views",
            line={"color": THEME["primary"], "width": 2.3},
            fill="tozeroy",
            fillcolor="rgba(16, 117, 100, 0.075)",
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>%{y:,.0f} total views<extra></extra>",
        )
    )
    layout = chart_layout(height=height, y_title="Daily Views", log_y=log_y)
    layout["hovermode"] = "x unified"
    if show_ranges and len(daily) > 45:
        layout["xaxis"]["rangeselector"] = {
            "bgcolor": "#eef3f0",
            "activecolor": "#bfdfd3",
            "bordercolor": "rgba(148, 163, 184, 0.2)",
            "borderwidth": 1,
            "font": {"color": "#344844", "size": 11},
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
        "#107564" if (s == top_val and top_val > 0)
        else "#426c9b" if s >= avg_val and s > 0
        else "#9cafb0"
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
            annotation_font={"color": "#586c6e", "size": 11},
            annotation_position="top right",
        )
    layout = chart_layout(height=height, y_title="Positive windows", margin={"l": 12, "r": 12, "t": 22, "b": 100})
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
            marker={"colors": [color, "#e1e9e5"], "line": {"width": 0}},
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
                    f"<b style='font-size:30px;color:#192d30'>{val:.1f}%</b>"
                    "<br><span style='font-size:11px;color:#586c6e;letter-spacing:0.04em'>SPIKE PROBABILITY</span>"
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
    daily = summary["daily_views"]
    articles = summary["article_summary"]
    dates = f"{summary['date_start']:%d %b %Y} – {summary['date_end']:%d %b %Y}"
    st.markdown(
        f'<div class="overview"><div><h1>Wikipedia attention</h1>'
        f'<p>Daily readership and seven-day spike patterns across {len(articles)} English Wikipedia articles.</p></div>'
        '<div class="period"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7">'
        '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M7 2v6M17 2v6M3 11h18"/></svg>'
        f'{dates}</div></div>', unsafe_allow_html=True,
    )
    peak = daily.loc[daily["views"].idxmax()]
    labelled = summary["normal_cases"] + summary["spike_cases"]
    stats = [
        ("Total pageviews", f"{daily['views'].sum():,}", f"{len(daily)} days of observations"),
        ("Daily average", f"{daily['views'].mean():,.0f}", "Across all articles"),
        ("Peak daily views", f"{peak['views']:,}", f"{peak['date']:%d %B %Y}"),
        ("Spike rate", f"{summary['spike_rate_pct']:.2f}%", f"{summary['spike_cases']:,} of {labelled:,} windows"),
    ]
    st.markdown('<div class="stats">' + ''.join(metric_html(*row) for row in stats) + '</div>', unsafe_allow_html=True)

    trend, leaders = st.columns([1.95, 1], gap="small")
    with trend, st.container(border=True, key="trend_panel"):
        panel_header("Daily pageviews", "Combined traffic for all tracked articles")
        period = st.segmented_control("Show recent traffic", ["30D", "90D", "6M", "1Y"],
                                      default="1Y", label_visibility="collapsed", selection_mode="single") or "1Y"
        cutoff = {"30D": pd.Timedelta(days=30), "90D": pd.Timedelta(days=90),
                  "6M": pd.DateOffset(months=6), "1Y": pd.DateOffset(years=1)}[period]
        recent = daily.loc[daily["date"] > daily["date"].max() - cutoff]
        fig = make_daily_views_chart(recent, height=291, show_ranges=False)
        fig.update_yaxes(title=None, rangemode="tozero", tickformat="~s", nticks=5)
        fig.update_xaxes(showgrid=False, nticks=6, tickformat="%d %b" if len(recent) <= 90 else "%b")
        high = recent.loc[recent["views"].idxmax()]
        fig.add_scatter(x=[high["date"]], y=[high["views"]], mode="markers", hoverinfo="skip",
                        marker=dict(size=9, color="#bc5527", line=dict(width=1.5, color="white")))
        fig.update_layout(showlegend=False, margin=dict(l=0, r=12, b=12, t=14))
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
        st.caption(f"Highest traffic in this period  ·  {high['views']:,} views on {high['date']:%d %b %Y}")
    with leaders, st.container(border=True, key="rank_panel"):
        panel_header("Spike windows by article", "Top six articles · full year")
        top = articles.head(6)
        scale = max(1, top["spikes"].max())
        rows = "".join(
            f'<div><div class="rank-name"><span>{html.escape(clean_name(row.article_title))}</span>'
            f'<strong>{row.spikes}</strong></div><div class="track">'
            f'<span style="width:{row.spikes / scale * 100:.2f}%"></span></div></div>'
            for row in top.itertuples()
        )
        st.markdown(f'<div class="ranking">{rows}</div>', unsafe_allow_html=True)
        if st.button("Explore all articles", icon=":material/arrow_forward:", width="stretch"):
            st.session_state["active_page"] = "Attention Analytics"
            st.rerun()
    st.caption("A window counts when at least one of the next seven days reaches 3× the prior 28-day median and 2,000 views. Windows can overlap.")
    with st.expander("All articles by spike frequency"):
        st.plotly_chart(make_spikes_bar_chart(articles), width="stretch", theme=None)
    with st.expander("Data and methodology"):
        st.write(f"{summary['total_records']:,} daily records · {summary['normal_cases']:,} negative windows · "
                 f"{summary['spike_cases']:,} positive windows")
        if hn_df is not None:
            st.write(f"{len(hn_df):,} Hacker News stories matched to the tracked topics.")
        render_methodology()
        if tuned_df is not None:
            st.dataframe(tuned_df, width="stretch", hide_index=True)


def render_analytics(wsa_df, hn_df):
    section_header("Attention Analytics", "Compare article traffic, spike thresholds and Hacker News coverage.", first=True)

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
        kpi_card("Filtered Views", f"{int(daily['views'].sum()):,}", f"{len(selected)} selected topics")
    with m2:
        kpi_card("Avg Daily Views", f"{round(daily['views'].mean()):,}", f"{len(daily)} days in window")
    with m3:
        kpi_card("Peak Day Views", f"{int(peak['views']):,}", f"{peak['date']:%Y-%m-%d}")
    with m4:
        kpi_card("Spike windows", f"{summary['spike_cases']:,}", f"{summary['spike_rate_pct']:.2f}% of labelled days")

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
            panel_header("Spike windows by Article", "Ranked comparison within the selected date window.")
            st.plotly_chart(make_spikes_bar_chart(summary["article_summary"], height=365), width="stretch", theme=None)

        if len(selected) > 1:
            with st.container(border=True):
                comp_list = selected[:8]
                sub = "Showing up to 8 selected articles for visual readability." if len(selected) > 8 else "Direct comparison of daily pageview trajectories."
                panel_header("Multi-Article Comparison", sub)
                comp_df = filtered[filtered["article_title"].isin(comp_list)].copy()
                comp_df["Topic"] = comp_df["article_title"].apply(clean_name)
                palette = ["#107564", "#426c9b", "#238979", "#ae681f", "#af4134", "#745da5", "#568726", "#bc5728"]
                fig = px.line(comp_df, x="date", y="views", color="Topic", color_discrete_sequence=palette)
                layout = chart_layout(height=380, y_title="Daily Views", log_y=log_y, margin={"l": 12, "r": 12, "t": 48, "b": 28})
                layout["hovermode"] = "x unified"
                layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#425759", "size": 11}}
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
            kpi_card("Total Views", f"{int(art_df['views'].sum()):,}", clean_name(topic))
        with a2:
            kpi_card("Median 28d Baseline", f"{art_df['baseline_28d'].median():,.0f}" if art_df["baseline_28d"].notna().any() else "—", "Rolling median traffic")
        with a3:
            kpi_card("Peak Day", f"{int(peak_art['views']):,}", f"{peak_art['date']:%Y-%m-%d}")
        with a4:
            kpi_card("Spike Labels (next 7d)", f"{len(spikes)}", f"{rate:.2f}% of {len(valid)} labelled days")

        with st.container(border=True):
            panel_header(f"{clean_name(topic)} — Views vs. Baseline & 3× Threshold", "Red dots mark dates followed by a spike within seven days.")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=art_df["date"], y=art_df["views"], name="Daily views", mode="lines", line={"color": THEME["primary"], "width": 2.1}, fill="tozeroy", fillcolor="rgba(16, 117, 100, 0.13)"))
            if art_df["baseline_28d"].notna().any():
                fig.add_trace(go.Scatter(x=art_df["date"], y=art_df["baseline_28d"], name="28d median baseline", mode="lines", line={"color": THEME["muted"], "width": 1.6, "dash": "dot"}))
                fig.add_trace(go.Scatter(x=art_df["date"], y=art_df["threshold"], name="Spike threshold (max(3×, 2k))", mode="lines", line={"color": THEME["amber"], "width": 1.4, "dash": "dash"}))
            if not spikes.empty:
                fig.add_trace(go.Scatter(x=spikes["date"], y=spikes["views"], name="Next-7d spike label", mode="markers", marker={"color": THEME["rose"], "size": 7.5, "line": {"color": "#FFE4E6", "width": 0.9}}))
            layout = chart_layout(height=405, y_title="Daily Views", log_y=log_y, margin={"l": 12, "r": 12, "t": 48, "b": 32})
            layout["hovermode"] = "x unified"
            layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#425759", "size": 11}}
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
                    "spikes": "Spike windows",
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
                    "Spike windows": st.column_config.NumberColumn(format="%d"),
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
    section_header("Spike Prediction", "Estimate whether an article will see a surge in views over the next seven days.", first=True)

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
            panel_header("Historical examples", "Choose a topic, then load its latest labelled date or a date preceding a spike.")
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
                    kind = "most recent positive window" if not spike_sub.empty else "latest day (no spikes recorded)"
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
            panel_header("Forecast inputs", "Review the values below before running the model.")
            with st.form("pred_form", border=False):
                article = st.selectbox(
                    "Wikipedia article",
                    ALLOWED_ARTICLES,
                    index=ALLOWED_ARTICLES.index(cur["article_title"]),
                    format_func=clean_name,
                )

                st.caption("Pageviews and recent averages")
                c1, c2 = st.columns(2)
                with c1:
                    views = st.number_input("Forecast day views", min_value=0.0, value=float(cur["views"]), step=100.0, format="%.0f")
                    avg_3d = st.number_input("3-day average views", min_value=0.0, value=float(cur["views_avg_3d"]), step=100.0, format="%.2f")
                    ratio = st.number_input("Views growth ratio", min_value=0.0, value=float(cur["views_growth_ratio"]), step=0.05, format="%.4f", help="Typically forecast day views divided by 28-day median baseline.")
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
            panel_header("Seven-day forecast", "Random Forest · Wikipedia pageviews")
            stored = st.session_state["pred_output"]
            if not stored:
                st.write("Choose an article and load a saved date, or enter your own values. Then select **Generate Prediction**.")
                st.divider()
                st.caption("Try the Moon example")
                st.write("Select **Moon** and **Real spike day** to replay 8 December 2026. Compare the forecast with the known outcome.")
            else:
                res, inp = stored
                prob = res["spike_probability"]
                norm_prob = res["normal_probability"]
                risk_cls, risk_label, risk_color = get_risk(prob)
                v_cls = "spike" if res["prediction"] == 1 else "normal"

                st.markdown(
                    f'<div style="text-align:center; margin-top:4px;">'
                    f'<div style="font-size:13px; color:#586c6e;">{html.escape(clean_name(res["article_title"]))}</div>'
                    f'<span class="verdict-pill {v_cls}">{html.escape(res["result"])}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(make_probability_ring(prob, risk_color), width="stretch", theme=None, config={"displayModeBar": False})

                st.markdown(
                    f'<div style="text-align:center; margin-top:-6px;">'
                    f'<span class="risk-tag {risk_cls}">{html.escape(risk_label)}</span>'
                    f'<div style="font-size:11px; color:#586c6e; margin-top:8px; line-height:1.45;">'
                    f"Low below 40% · Moderate 40–69% · High from 70%.</div></div>",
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
                            f'background:#f3f6f4; border:1px solid rgba(148,163,184,0.16);">'
                            f'<div style="display:flex; justify-content:space-between; font-size:12px;">'
                            f'<span style="color:#586c6e;">Historical view percentile</span>'
                            f'<strong style="color:#192d30;">{pct:.0f}th</strong></div>'
                            f'<div class="pct-track"><div class="pct-fill" style="width:{pct:.1f}%"></div></div>'
                            f'<div style="font-size:11px; color:#586c6e;">'
                            f'Median for {html.escape(clean_name(inp["article_title"]))}: {med:,.0f} views/day'
                            f"</div></div>",
                            unsafe_allow_html=True,
                        )


def render_model_performance(model, tuned_df, ba_df, scaling_df, test_df):
    section_header("Model Performance", "How well did the models identify spikes on later dates?", first=True)

    if test_df is not None and not test_df.empty:
        y_true = test_df["attention_spike_next_7d"].astype(int)
        y_pred = test_df["predicted_spike"].astype(int)
        y_prob = test_df["spike_probability"].astype(float)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Test Precision", f"{precision_score(y_true, y_pred, zero_division=0):.3f}", "7 correct alerts out of 15")
        with c2:
            kpi_card("Test Recall", f"{recall_score(y_true, y_pred, zero_division=0):.3f}", "7 of 22 positive windows found")
        with c3:
            kpi_card("Test F1 Score", f"{f1_score(y_true, y_pred, zero_division=0):.3f}", "Precision–recall balance")
        with c4:
            kpi_card("Test PR-AUC", f"{average_precision_score(y_true, y_prob):.3f}", f"{len(test_df):,} held-out rows")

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
                fig = px.bar(long_df, x="Metric", y="Score", color="Model", barmode="group", color_discrete_sequence=["#475569", "#107564", "#426c9b"])
                layout = chart_layout(height=370, y_title="Score", margin={"l": 12, "r": 12, "t": 48, "b": 30})
                layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#425759"}}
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
                    fig.add_trace(go.Bar(name="After", x=ba_df["Model"], y=ba_df["F1 Score_After"], marker={"color": THEME["primary"]}))
                    layout = chart_layout(height=320, y_title="F1 Score", margin={"l": 12, "r": 12, "t": 48, "b": 30})
                    layout["barmode"] = "group"
                    layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#425759"}}
                    fig.update_layout(**layout)
                    st.plotly_chart(fig, width="stretch", theme=None)
        with col2:
            if scaling_df is not None:
                with st.container(border=True):
                    panel_header("Feature Scaling Impact", "Cross-validation and test PR-AUC with vs. without scaling.")
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name="CV PR-AUC", x=scaling_df["Approach"], y=scaling_df["CV PR-AUC"], marker={"color": THEME["blue"]}))
                    fig.add_trace(go.Bar(name="Test PR-AUC", x=scaling_df["Approach"], y=scaling_df["Test PR-AUC"], marker={"color": THEME["secondary"]}))
                    layout = chart_layout(height=320, y_title="PR-AUC", margin={"l": 12, "r": 12, "t": 48, "b": 30})
                    layout["barmode"] = "group"
                    layout["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#425759"}}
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
                            colorscale=[[0.0, "#516568"], [0.15, "#347969"], [1.0, "#084c40"]],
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
                        template="plotly_white",
                        height=340,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        margin={"l": 16, "r": 16, "t": 20, "b": 28},
                        xaxis={"type": "category", "side": "bottom", "tickfont": {"color": "#425759", "size": 12}},
                        yaxis={"type": "category", "autorange": "reversed", "tickfont": {"color": "#425759", "size": 12}},
                        hoverlabel={"bgcolor": "#111A30", "bordercolor": "#107564", "font": {"color": "#F8FAFC"}},
                    )
                    st.plotly_chart(fig_cm, width="stretch", theme=None)
            with d2:
                with st.container(border=True):
                    panel_header("Precision–Recall Curve", "Key evaluation curve for imbalanced spike prediction.")
                    prec_v, rec_v, _ = precision_recall_curve(y_true, y_prob)
                    base_rate = float(y_true.mean())
                    fig_pr = go.Figure()
                    fig_pr.add_trace(go.Scatter(x=rec_v, y=prec_v, mode="lines", name=f"Random Forest ({average_precision_score(y_true, y_prob):.3f})", line={"color": THEME["primary"], "width": 2.4}, fill="tozeroy", fillcolor="rgba(16, 117, 100, 0.14)"))
                    fig_pr.add_trace(go.Scatter(x=[0, 1], y=[base_rate, base_rate], mode="lines", name=f"Random baseline ({base_rate:.3f})", line={"color": THEME["muted"], "width": 1.4, "dash": "dash"}))
                    layout_pr = chart_layout(height=340, y_title="Precision", x_title="Recall", margin={"l": 12, "r": 12, "t": 48, "b": 32})
                    layout_pr["yaxis"]["range"] = [0, 1.02]
                    layout_pr["legend"] = {"orientation": "h", "y": 1.03, "yanchor": "bottom", "x": 0, "xanchor": "left", "font": {"color": "#425759"}}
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
                        marker={"color": [THEME["primary"] if g != "Article indicator" else THEME["blue"] for g in top["group"]]},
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
            st.markdown('<div class="target-box"><div class="t-k">Step 1 · Baseline</div><div class="t-v">28-Day Median</div><div class="t-s">Median daily views from day t−28 to t−1 (UTC)</div></div>', unsafe_allow_html=True)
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
            panel_header("Model Architecture", "Settings from the saved Random Forest pipeline.")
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
                panel_header("Collection Summary", "Sources and coverage dates")
                st.dataframe(coll_df, width="stretch", hide_index=True)
        if eda_df is not None:
            with st.container(border=True):
                panel_header("EDA Summary", "Labelled and excluded article-days")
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
                "- Short test period (22 positive windows) introduces metric uncertainty."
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
            """
                <div class="identity">
                    <svg viewBox="0 0 44 44" fill="none" aria-hidden="true">
                    <rect width="44" height="44" rx="9" fill="#105c50"/>
                    <path d="M8 19v7m7-14v20m7-24v28m7-20v13m7-10v6" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
                    </svg><strong>The Internet’s<br>Memory</strong>
                </div>
                <div class="nav-label">Dashboard</div>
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
                    Historical data · Wikimedia &amp; HN<br>
                    CS4135 · UMT Lahore
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    active_page = st.session_state["active_page"]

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
            <span><strong>The Internet's Memory</strong> · Wikipedia readership</span>
            <span>CS4135 Data Science Technologies · UMT Lahore</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
