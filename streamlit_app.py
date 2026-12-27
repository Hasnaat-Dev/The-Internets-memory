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
    page_title="The Internet's Memory",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_PATH = PROJECT_DIR / "models" / "final_model.joblib"

# Same 20 articles used in backend/main.py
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
    "0 - Monday",
    "1 - Tuesday",
    "2 - Wednesday",
    "3 - Thursday",
    "4 - Friday",
    "5 - Saturday",
    "6 - Sunday",
]

MONTHS = [
    "1 - January",
    "2 - February",
    "3 - March",
    "4 - April",
    "5 - May",
    "6 - June",
    "7 - July",
    "8 - August",
    "9 - September",
    "10 - October",
    "11 - November",
    "12 - December",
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

PAGES = [
    "Overview",
    "Attention Analytics",
    "Spike Prediction",
    "Model Performance",
    "About the Project",
]

METHODOLOGY = [
    ("Data Collection", "Daily English Wikipedia pageviews and Hacker News story counts across 20 topics."),
    ("Feature Engineering", "3-day and 7-day rolling averages, 28-day median baseline, growth ratio, HN counts, and calendar fields."),
    ("Machine Learning", "Tuned Random Forest pipeline with StandardScaler and OneHotEncoder."),
    ("Prediction Horizon", "Estimates at the end of day t whether a spike happens in the next 7 days."),
]

ACCENT = "#6675E8"
ACCENT_SOFT = "#A9B6FF"
GREEN = "#22C55E"
AMBER = "#F59E0B"
RED = "#EF4444"
MUTED = "#94A3B8"


def clean_name(name):
    return str(name).replace("_", " ")


def get_risk(prob_pct):
    # Display bands for the UI only (same thresholds as the original React app)
    if prob_pct >= 70:
        return "High risk", RED
    if prob_pct >= 40:
        return "Moderate risk", AMBER
    return "Low risk", GREEN


def style_chart(fig, height=340, y_title=None, log_y=False, bottom=30):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=20, b=bottom),
        font=dict(color="#E8ECF8", size=12),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", linecolor="#232E52"),
        yaxis=dict(
            title=y_title,
            type="log" if log_y else "linear",
            gridcolor="rgba(148,163,184,0.12)",
            linecolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def add_styles():
    st.markdown(
        """
        <style>
        #MainMenu, footer { visibility: hidden; }
        .stApp { background-color: #0B1020; }
        .block-container { max-width: 1280px; padding-top: 1.5rem; }

        section[data-testid="stSidebar"] {
            background-color: #0E1428;
            border-right: 1px solid #232E52;
        }
        .sidebar-title { font-size: 15px; font-weight: 700; color: #F1F5FF; }
        .sidebar-sub { font-size: 12px; color: #94A3B8; margin-bottom: 12px; }
        .status-line {
            margin-top: 16px;
            padding: 10px 12px;
            background: #121830;
            border: 1px solid #232E52;
            border-radius: 8px;
            font-size: 12px;
            color: #CBD5E1;
        }

        .hero {
            padding: 24px 28px;
            border-radius: 14px;
            background: linear-gradient(125deg, #151D45, #293684);
            border: 1px solid #303E73;
            margin-bottom: 18px;
        }
        .hero h1 { color: #FFFFFF; font-size: 32px; margin: 0 0 8px 0; }
        .hero p { color: #CBD5F5; font-size: 14px; margin: 0; }
        .horizon-box {
            border-left: 2px dashed rgba(169,182,255,0.5);
            padding-left: 16px;
            text-align: center;
            color: #CBD5F5;
            font-size: 12px;
        }
        .horizon-box strong { display: block; font-size: 42px; color: #FFFFFF; line-height: 1.05; }

        .stat-card {
            background: #121830;
            border: 1px solid #232E52;
            border-top: 3px solid #6675E8;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .stat-card.slate { border-top-color: #64748B; }
        .stat-card.amber { border-top-color: #F59E0B; }
        .stat-card.green { border-top-color: #22C55E; }
        .stat-label { font-size: 12px; color: #94A3B8; }
        .stat-value { font-size: 26px; font-weight: 700; color: #F8FAFC; margin: 4px 0; }
        .stat-note { font-size: 11px; color: #94A3B8; }

        .method-box {
            background: #121830;
            border: 1px solid #232E52;
            border-radius: 10px;
            padding: 16px;
            min-height: 140px;
        }
        .method-box h4 { font-size: 14px; margin: 6px 0; color: #F1F5FF; }
        .method-box p { font-size: 12.5px; color: #94A3B8; margin: 0; }
        .step-num {
            display: inline-block;
            width: 24px; height: 24px; line-height: 24px;
            text-align: center;
            border-radius: 50%;
            background: rgba(102,117,232,0.25);
            color: #C7D2FE;
            font-size: 12px;
            font-weight: 700;
        }
        .verdict {
            display: inline-block;
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 13px;
            font-weight: 600;
            margin: 6px 0;
        }
        .verdict.spike { background: rgba(239,68,68,0.18); color: #FCA5A5; }
        .verdict.normal { background: rgba(34,197,94,0.16); color: #86EFAC; }
        .footer-bar {
            margin-top: 32px;
            padding-top: 12px;
            border-top: 1px solid #232E52;
            font-size: 12px;
            color: #94A3B8;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def stat_card(label, value, note, tone="indigo"):
    st.markdown(
        f'<div class="stat-card {tone}">'
        f'<div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div>'
        f'<div class="stat-note">{note}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, f"Model file not found: {MODEL_PATH.name}"
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as err:
        return None, str(err)


@st.cache_data
def load_csv(filename, parse_dates=None):
    path = DATA_DIR / filename
    if not path.exists():
        return None, f"File not found: data/processed/{filename}"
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


def daily_views_chart(daily, log_y=False, height=320):
    fig = go.Figure(
        go.Scatter(
            x=daily["date"],
            y=daily["views"],
            mode="lines",
            line=dict(color=ACCENT, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(102,117,232,0.20)",
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.0f} views<extra></extra>",
        )
    )
    return style_chart(fig, height=height, y_title="Total Daily Views", log_y=log_y)


def spikes_bar_chart(article_summary, height=360):
    ranked = article_summary.sort_values("spikes", ascending=False).copy()
    ranked["label"] = ranked["article_title"].apply(clean_name)
    top_val = int(ranked["spikes"].max()) if len(ranked) else 0
    colors = [ACCENT if (s == top_val and top_val > 0) else "#3B4A9E" for s in ranked["spikes"]]

    fig = go.Figure(
        go.Bar(
            x=ranked["label"],
            y=ranked["spikes"],
            marker=dict(color=colors),
            customdata=np.stack([ranked["spike_rate_pct"], ranked["total_views"]], axis=-1),
            hovertemplate="<b>%{x}</b><br>Spikes: %{y}<br>Rate: %{customdata[0]:.2f}%<br>Views: %{customdata[1]:,.0f}<extra></extra>",
        )
    )
    fig = style_chart(fig, height=height, y_title="Spike Events", bottom=95)
    fig.update_xaxes(tickangle=-40)
    return fig


def probability_ring(prob_pct, color):
    val = min(100.0, max(0.0, prob_pct))
    fig = go.Figure(
        go.Pie(
            values=[val, max(0.0, 100.0 - val)],
            hole=0.75,
            sort=False,
            marker=dict(colors=[color, "#1E2949"]),
            textinfo="none",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=200,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=8, b=8),
        showlegend=False,
        annotations=[
            dict(
                text=f"<b>{val:.1f}%</b><br>spike prob.",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16, color="#F8FAFC"),
            )
        ],
    )
    return fig


def show_methodology():
    cols = st.columns(4)
    for i, (col, (title, desc)) in enumerate(zip(cols, METHODOLOGY), start=1):
        with col:
            st.markdown(
                f'<div class="method-box"><span class="step-num">{i}</span>'
                f"<h4>{title}</h4><p>{desc}</p></div>",
                unsafe_allow_html=True,
            )


def show_overview(summary, hn_df, tuned_df):
    st.markdown('<div class="hero">', unsafe_allow_html=True)
    left, mid, right = st.columns([2.2, 1.5, 0.7])
    with left:
        st.markdown(
            "<h1>Online Attention Intelligence</h1>"
            "<p>Track historical Wikipedia pageviews and predict whether a topic is likely to spike in the next 7 days.</p>",
            unsafe_allow_html=True,
        )
    with mid:
        recent = summary["daily_views"].tail(90)
        spark = go.Figure(
            go.Scatter(
                x=recent["date"],
                y=recent["views"],
                mode="lines",
                line=dict(color=ACCENT_SOFT, width=2.2),
                fill="tozeroy",
                fillcolor="rgba(102,117,232,0.22)",
                hovertemplate="%{x|%b %d}: %{y:,.0f} views<extra></extra>",
            )
        )
        spark.update_layout(
            height=120,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0, r=0, t=4, b=4),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        st.plotly_chart(spark, width="stretch", theme=None, config={"displayModeBar": False})
        st.caption(f"Daily views, last {len(recent)} days")
    with right:
        st.markdown(
            '<div class="horizon-box"><strong>7</strong>day prediction<br>horizon</div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        stat_card("Total Articles", f"{summary['total_articles']:,}", "Wikipedia topics tracked")
    with c2:
        stat_card("Historical Records", f"{summary['total_records']:,}", "Daily pageview rows", "slate")
    with c3:
        stat_card("Spike Events", f"{summary['spike_cases']:,}", f"{summary['spike_rate_pct']:.1f}% of labelled cases", "amber")
    with c4:
        stat_card("Normal Cases", f"{summary['normal_cases']:,}", f"{100 - summary['spike_rate_pct']:.1f}% of labelled cases", "green")

    date_span = f"{summary['date_start']:%Y-%m-%d} to {summary['date_end']:%Y-%m-%d}"
    hn_text = f"{len(hn_df):,}" if hn_df is not None else "—"
    rf_note = "—"
    if tuned_df is not None and "Model" in tuned_df.columns:
        rf_rows = tuned_df[tuned_df["Model"].str.contains("Random Forest", case=False, na=False)]
        if len(rf_rows):
            rf_note = f"{float(rf_rows['F1 Score'].iloc[0]):.3f} (PR-AUC {float(rf_rows['PR-AUC'].iloc[0]):.3f})"
    st.caption(f"Data range: **{date_span}**  |  Hacker News stories: **{hn_text}**  |  Model: **Random Forest**  |  Test F1: **{rf_note}**")

    st.subheader("Attention Analytics")
    with st.container(border=True):
        st.markdown("**Daily Wikipedia Pageviews**")
        st.caption(f"{len(summary['daily_views'])} days across {summary['total_articles']} tracked articles")
        st.plotly_chart(daily_views_chart(summary["daily_views"], height=300), width="stretch", theme=None)

    with st.container(border=True):
        st.markdown("**Article Attention Spike Analysis**")
        st.caption("Ranked from most to fewest recorded spikes. Hover for details.")
        st.plotly_chart(spikes_bar_chart(summary["article_summary"], height=350), width="stretch", theme=None)

    st.subheader("Methodology")
    show_methodology()


def show_analytics(wsa_df, hn_df):
    st.header("Attention Analytics")
    st.caption("Filter by topic or date range, compare articles, and inspect individual spike thresholds.")

    min_d = wsa_df["date"].min().date()
    max_d = wsa_df["date"].max().date()

    f1, f2, f3 = st.columns([2.2, 1.3, 0.7])
    with f1:
        selected = st.multiselect("Articles", ALLOWED_ARTICLES, default=ALLOWED_ARTICLES, format_func=clean_name)
    with f2:
        date_range = st.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    with f3:
        st.write("")
        log_y = st.toggle("Log scale", value=False)

    if not selected:
        st.warning("Pick at least one article.")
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
        st.info("No rows match that filter.")
        return

    summary = summarize_spikes(filtered)
    daily = summary["daily_views"]
    peak = daily.loc[daily["views"].idxmax()]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        stat_card("Total Views", f"{int(daily['views'].sum()):,}", f"{len(selected)} articles")
    with m2:
        stat_card("Avg Daily Views", f"{int(daily['views'].mean()):,}", f"{len(daily)} days", "slate")
    with m3:
        stat_card("Peak Day", f"{int(peak['views']):,}", f"{peak['date']:%Y-%m-%d}", "amber")
    with m4:
        stat_card("Spike Events", f"{summary['spike_cases']:,}", f"{summary['spike_rate_pct']:.2f}% rate", "green")

    tab_all, tab_one, tab_tbl = st.tabs(["Overview Charts", "Article Details", "Summary Table & HN"])

    with tab_all:
        st.plotly_chart(daily_views_chart(daily, log_y=log_y, height=330), width="stretch", theme=None)
        st.plotly_chart(spikes_bar_chart(summary["article_summary"], height=360), width="stretch", theme=None)

        if len(selected) > 1:
            comp_list = selected[:8]
            st.markdown("**Compare Articles**" + (" (first 8 shown)" if len(selected) > 8 else ""))
            comp_df = filtered[filtered["article_title"].isin(comp_list)].copy()
            comp_df["Topic"] = comp_df["article_title"].apply(clean_name)
            fig = px.line(comp_df, x="date", y="views", color="Topic")
            fig = style_chart(fig, height=350, y_title="Daily Views", log_y=log_y)
            fig.update_layout(legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig, width="stretch", theme=None)

    with tab_one:
        topic = st.selectbox("Choose an article", selected, format_func=clean_name)
        art_df = filtered[filtered["article_title"] == topic].sort_values("date").copy()
        art_df["threshold"] = np.maximum(art_df["baseline_28d"] * 3.0, 2000.0)
        valid = art_df.dropna(subset=["attention_spike_next_7d"])
        spikes = valid[valid["attention_spike_next_7d"] == 1]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=art_df["date"], y=art_df["views"], name="Daily views", mode="lines", line=dict(color=ACCENT, width=2)))
        if art_df["baseline_28d"].notna().any():
            fig.add_trace(go.Scatter(x=art_df["date"], y=art_df["baseline_28d"], name="28d median", mode="lines", line=dict(color=MUTED, dash="dot")))
            fig.add_trace(go.Scatter(x=art_df["date"], y=art_df["threshold"], name="3x threshold (min 2k)", mode="lines", line=dict(color=AMBER, dash="dash")))
        if not spikes.empty:
            fig.add_trace(go.Scatter(x=spikes["date"], y=spikes["views"], name="Spike in next 7d", mode="markers", marker=dict(color=RED, size=7)))
        fig = style_chart(fig, height=370, y_title="Daily Views", log_y=log_y)
        fig.update_layout(legend=dict(orientation="h", y=-0.22))
        st.plotly_chart(fig, width="stretch", theme=None)

        peak_art = art_df.loc[art_df["views"].idxmax()]
        rate = (len(spikes) / len(valid) * 100) if len(valid) else 0.0
        st.caption(
            f"Peak day: **{peak_art['date']:%Y-%m-%d}** ({int(peak_art['views']):,} views)  |  "
            f"Median 28d baseline: **{art_df['baseline_28d'].median():,.0f}**  |  "
            f"Labelled spike days: **{len(spikes)} / {len(valid)}** ({rate:.2f}%)"
        )

        if hn_df is not None and "search_topic" in hn_df.columns:
            art_hn = hn_df[hn_df["search_topic"] == topic].copy()
            st.markdown(f"**Hacker News stories — {clean_name(topic)}**")
            if art_hn.empty:
                st.info("No matched Hacker News stories for this topic.")
            else:
                art_hn["month"] = art_hn["created_at"].dt.tz_convert("UTC").dt.strftime("%Y-%m")
                monthly = art_hn.groupby("month", as_index=False)["story_id"].count()
                fig_hn = go.Figure(go.Bar(x=monthly["month"], y=monthly["story_id"], marker=dict(color="#38BDF8")))
                st.plotly_chart(style_chart(fig_hn, height=240, y_title="Stories"), width="stretch", theme=None)
                st.caption(f"Total matched stories: {len(art_hn):,}. Current points and comments are not used by the model.")

    with tab_tbl:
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
        st.download_button(
            "Download summary CSV",
            tbl.to_csv(index=False).encode("utf-8"),
            "article_attention_summary.csv",
            "text/csv",
        )

        if hn_df is not None and "search_topic" in hn_df.columns:
            st.markdown("**Hacker News Stories by Topic**")
            hn_counts = hn_df.groupby("search_topic", as_index=False)["story_id"].count().sort_values("story_id", ascending=False)
            hn_counts["Topic"] = hn_counts["search_topic"].apply(clean_name)
            fig_hnt = go.Figure(go.Bar(x=hn_counts["Topic"], y=hn_counts["story_id"], marker=dict(color="#38BDF8")))
            fig_hnt = style_chart(fig_hnt, height=320, y_title="Stories", bottom=95)
            fig_hnt.update_xaxes(tickangle=-40)
            st.plotly_chart(fig_hnt, width="stretch", theme=None)


def show_prediction(model, model_error, mr_df):
    st.header("Spike Prediction")
    st.caption("Uses the trained Random Forest model (`models/final_model.joblib`) to estimate spike probability in the next 7 days.")

    if model is None:
        st.error(f"Could not load model: {model_error}")
        return

    if "inputs" not in st.session_state:
        st.session_state["inputs"] = dict(DEFAULT_INPUT)
    if "pred_output" not in st.session_state:
        st.session_state["pred_output"] = None
    if "input_note" not in st.session_state:
        st.session_state["input_note"] = "Default example values."

    left, right = st.columns([1.6, 1.0], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("**Load real data from dataset (optional)**")
            q1, q2, q3 = st.columns([1.5, 1, 1])
            cur_art = st.session_state["inputs"]["article_title"]
            with q1:
                pick = st.selectbox("Topic", ALLOWED_ARTICLES, index=ALLOWED_ARTICLES.index(cur_art), format_func=clean_name, label_visibility="collapsed")
            with q2:
                btn_latest = st.button("Load latest day", width="stretch", disabled=mr_df is None)
            with q3:
                btn_spike = st.button("Load real spike day", width="stretch", disabled=mr_df is None)

            if mr_df is not None and (btn_latest or btn_spike):
                sub = mr_df[mr_df["article_title"] == pick].sort_values("date")
                if btn_spike:
                    spike_sub = sub[sub["attention_spike_next_7d"] == 1]
                    row = spike_sub.iloc[-1] if not spike_sub.empty else sub.iloc[-1]
                    kind = "recent spike day" if not spike_sub.empty else "latest day"
                else:
                    row = sub.iloc[-1]
                    kind = "latest day"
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
                st.session_state["input_note"] = f"Loaded {clean_name(pick)} {kind} ({row['date']:%Y-%m-%d}, actual label: {actual})."
                st.session_state["pred_output"] = None
                st.rerun()

            st.caption(st.session_state["input_note"])

        cur = st.session_state["inputs"]
        with st.container(border=True):
            st.markdown("**Input features**")
            with st.form("pred_form"):
                article = st.selectbox("Wikipedia article", ALLOWED_ARTICLES, index=ALLOWED_ARTICLES.index(cur["article_title"]), format_func=clean_name)
                c1, c2 = st.columns(2)
                with c1:
                    views = st.number_input("Previous day views", min_value=0.0, value=float(cur["views"]), step=100.0, format="%.0f")
                    avg_3d = st.number_input("3-day average views", min_value=0.0, value=float(cur["views_avg_3d"]), step=100.0, format="%.2f")
                    ratio = st.number_input("Views growth ratio", min_value=0.0, value=float(cur["views_growth_ratio"]), step=0.05, format="%.4f")
                    hn24 = st.number_input("Hacker News stories (24h)", min_value=0, value=int(cur["hn_stories_24h"]), step=1)
                    dow = st.selectbox("Day of week (0-6)", list(range(7)), index=int(cur["day_of_week"]), format_func=lambda i: DAYS[i])
                with c2:
                    baseline = st.number_input("28-day median views", min_value=1.0, value=max(1.0, float(cur["baseline_28d"])), step=100.0, format="%.2f")
                    avg_7d = st.number_input("7-day average views", min_value=0.0, value=float(cur["views_avg_7d"]), step=100.0, format="%.2f")
                    auto_ratio = st.checkbox("Calculate ratio as views / baseline", value=False)
                    hn72 = st.number_input("Hacker News stories (72h)", min_value=0, value=int(cur["hn_stories_72h"]), step=1)
                    month = st.selectbox("Month (1-12)", list(range(1, 13)), index=int(cur["month"]) - 1, format_func=lambda m: MONTHS[m - 1])

                submitted = st.form_submit_button("Generate prediction", type="primary", width="stretch")

            if submitted:
                if hn24 > hn72:
                    st.warning("24h Hacker News count is higher than the 72h count. Double-check if that was intended.")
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
                    with st.spinner("Running model..."):
                        st.session_state["pred_output"] = (run_prediction(model, payload), payload)
                except Exception as err:
                    st.session_state["pred_output"] = None
                    st.error(f"Prediction failed: {err}")

    with right:
        with st.container(border=True):
            st.markdown("**Prediction result**")
            stored = st.session_state["pred_output"]
            if not stored:
                st.info("Submit the form to see the prediction and spike probability.")
            else:
                res, inp = stored
                prob = res["spike_probability"]
                risk_label, risk_color = get_risk(prob)
                cls = "spike" if res["prediction"] == 1 else "normal"

                st.markdown(
                    f'<div style="text-align:center">'
                    f'<div style="color:#94A3B8;font-size:13px">{clean_name(res["article_title"])}</div>'
                    f'<span class="verdict {cls}">{res["result"]}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(probability_ring(prob, risk_color), width="stretch", theme=None, config={"displayModeBar": False})
                st.caption(f"Display band: **{risk_label}** (low <40%, moderate 40-69%, high 70%+). This is only a UI label, not a model threshold.")

                p1, p2 = st.columns(2)
                p1.metric("No Spike (0)", f"{res['normal_probability']:.2f}%")
                p2.metric("Spike (1)", f"{res['spike_probability']:.2f}%")

                st.divider()
                st.write(f"- Views / baseline: **{inp['views']:,.0f}** / **{inp['baseline_28d']:,.0f}** ({inp['views_growth_ratio']:.2f}x)")
                st.write(f"- 3d / 7d avg: **{inp['views_avg_3d']:,.0f}** / **{inp['views_avg_7d']:,.0f}**")
                st.write(f"- HN stories (24h / 72h): **{inp['hn_stories_24h']}** / **{inp['hn_stories_72h']}**")

                if mr_df is not None:
                    hist = mr_df[mr_df["article_title"] == inp["article_title"]]
                    if not hist.empty:
                        pct = (hist["views"] <= inp["views"]).mean() * 100
                        st.caption(
                            f"Historical median for {clean_name(inp['article_title'])}: "
                            f"{hist['views'].median():,.0f} views (input is around the {pct:.0f}th percentile)."
                        )


def show_model_performance(model, tuned_df, ba_df, scaling_df, test_df):
    st.header("Model Performance")
    st.caption("Metrics loaded from the saved evaluation files in `data/processed/`.")

    if test_df is not None and not test_df.empty:
        y_true = test_df["attention_spike_next_7d"].astype(int)
        y_pred = test_df["predicted_spike"].astype(int)
        y_prob = test_df["spike_probability"].astype(float)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            stat_card("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.3f}", "True positives / predicted spikes")
        with c2:
            stat_card("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.3f}", "Spikes caught out of 22", "amber")
        with c3:
            stat_card("F1 Score", f"{f1_score(y_true, y_pred, zero_division=0):.3f}", "Balance of precision & recall", "green")
        with c4:
            stat_card("PR-AUC", f"{average_precision_score(y_true, y_prob):.3f}", f"{len(test_df):,} test rows", "slate")

    tab_cmp, tab_test, tab_fi = st.tabs(["Model Comparison", "Test Set Diagnostics", "Feature Importances"])

    with tab_cmp:
        if tuned_df is not None:
            long_df = tuned_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
            fig = px.bar(long_df, x="Metric", y="Score", color="Model", barmode="group")
            fig = style_chart(fig, height=340, y_title="Score")
            fig.update_layout(legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig, width="stretch", theme=None)
            st.dataframe(tuned_df, width="stretch", hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            if ba_df is not None:
                st.markdown("**F1 Score Before vs After Tuning**")
                fig = go.Figure()
                fig.add_trace(go.Bar(name="Before", x=ba_df["Model"], y=ba_df["F1 Score_Before"], marker=dict(color="#475569")))
                fig.add_trace(go.Bar(name="After", x=ba_df["Model"], y=ba_df["F1 Score_After"], marker=dict(color=ACCENT)))
                fig = style_chart(fig, height=290, y_title="F1 Score")
                fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.25))
                st.plotly_chart(fig, width="stretch", theme=None)
        with col2:
            if scaling_df is not None:
                st.markdown("**Scaling Comparison**")
                fig = go.Figure()
                fig.add_trace(go.Bar(name="CV PR-AUC", x=scaling_df["Approach"], y=scaling_df["CV PR-AUC"], marker=dict(color="#38BDF8")))
                fig.add_trace(go.Bar(name="Test PR-AUC", x=scaling_df["Approach"], y=scaling_df["Test PR-AUC"], marker=dict(color=ACCENT_SOFT)))
                fig = style_chart(fig, height=290, y_title="PR-AUC")
                fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.25))
                st.plotly_chart(fig, width="stretch", theme=None)

        st.info("We picked Random Forest for the app because it had the best test Precision (0.467) and F1 score (0.378) on the imbalanced test split.")

    with tab_test:
        if test_df is None or test_df.empty:
            st.warning("test_predictions.csv not found.")
        else:
            y_true = test_df["attention_spike_next_7d"].astype(int)
            y_pred = test_df["predicted_spike"].astype(int)
            y_prob = test_df["spike_probability"].astype(float)

            d1, d2 = st.columns(2)
            with d1:
                cm = confusion_matrix(y_true, y_pred)
                text = [[f"TN: {cm[0,0]:,}", f"FP: {cm[0,1]:,}"], [f"FN: {cm[1,0]:,}", f"TP: {cm[1,1]:,}"]]
                fig_cm = go.Figure(
                    go.Heatmap(
                        z=cm,
                        x=["Pred: No Spike", "Pred: Spike"],
                        y=["Actual: No Spike", "Actual: Spike"],
                        text=text,
                        texttemplate="%{text}",
                        colorscale=[[0, "#141D3A"], [1, ACCENT]],
                        showscale=False,
                    )
                )
                fig_cm = style_chart(fig_cm, height=300)
                fig_cm.update_yaxes(autorange="reversed")
                st.plotly_chart(fig_cm, width="stretch", theme=None)
            with d2:
                prec_v, rec_v, _ = precision_recall_curve(y_true, y_prob)
                base_rate = float(y_true.mean())
                fig_pr = go.Figure()
                fig_pr.add_trace(go.Scatter(x=rec_v, y=prec_v, mode="lines", name="Random Forest", line=dict(color=ACCENT, width=2.2)))
                fig_pr.add_trace(go.Scatter(x=[0, 1], y=[base_rate, base_rate], mode="lines", name=f"Baseline ({base_rate:.3f})", line=dict(color=MUTED, dash="dash")))
                fig_pr = style_chart(fig_pr, height=300, y_title="Precision")
                fig_pr.update_xaxes(title="Recall")
                fig_pr.update_layout(legend=dict(orientation="h", y=-0.25))
                st.plotly_chart(fig_pr, width="stretch", theme=None)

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
            st.download_button("Download test predictions CSV", test_df.to_csv(index=False).encode("utf-8"), "test_predictions.csv", "text/csv")

    with tab_fi:
        fi = get_feature_importances(model)
        if fi is None or fi.empty:
            st.warning("Could not read feature importances from the model.")
        else:
            top = fi.head(15).sort_values("importance", ascending=True)
            fig_fi = go.Figure(
                go.Bar(
                    x=top["importance"] * 100,
                    y=top["feature"],
                    orientation="h",
                    marker=dict(color=[ACCENT if g != "Article indicator" else "#38BDF8" for g in top["group"]]),
                    hovertemplate="<b>%{y}</b><br>%{x:.2f}%<extra></extra>",
                )
            )
            fig_fi = style_chart(fig_fi, height=430)
            fig_fi.update_xaxes(title="Importance (%)")
            st.plotly_chart(fig_fi, width="stretch", theme=None)

            grouped = fi.groupby("group", as_index=False)["importance"].sum()
            grouped["Share (%)"] = grouped["importance"] * 100
            st.dataframe(
                grouped[["group", "Share (%)"]].rename(columns={"group": "Group"}),
                width="stretch",
                hide_index=True,
                column_config={"Share (%)": st.column_config.NumberColumn(format="%.2f%%")},
            )


def show_about(model, coll_df, eda_df):
    st.header("About the Project")
    st.caption("CS4135 Data Science Technologies — UMT Lahore")

    st.write(
        "**The Internet's Memory** uses daily English Wikipedia pageviews and Hacker News story counts "
        "to predict whether a tracked article will have an attention spike in the next 7 days. "
        "It only covers Wikipedia reading attention, not social media virality or search volume."
    )
    st.markdown(
        "**How the target (`attention_spike_next_7d`) is defined:**\n"
        "- Baseline = median daily views over the last 28 days (t-27 to t).\n"
        "- A spike day in the next 7 days (t+1 to t+7) has views >= 3x baseline **and** >= 2,000 views.\n"
        "- Label is `1` if at least one spike day occurs in the next 7 days, otherwise `0`."
    )

    show_methodology()
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Model details**")
            if model is not None and hasattr(model, "named_steps"):
                p = model.named_steps["model"].get_params()
                st.write(
                    f"- File: `models/final_model.joblib`\n"
                    f"- Model: `RandomForestClassifier`\n"
                    f"- n_estimators: `{p.get('n_estimators')}` | max_depth: `{p.get('max_depth')}` | min_samples_leaf: `{p.get('min_samples_leaf')}`\n"
                    f"- class_weight: `{p.get('class_weight')}`\n"
                    f"- Preprocessing: `StandardScaler` + `OneHotEncoder(handle_unknown='ignore')`"
                )
            else:
                st.info("Model details unavailable.")
    with c2:
        with st.container(border=True):
            st.markdown("**Data sources**")
            st.write(
                "- Wikimedia Pageviews API (human traffic, daily views for 20 articles).\n"
                "- Hacker News Search API by Algolia (story timestamps converted to 24h and 72h counts).\n"
                "- Current HN points and comment counts are left out of the model to avoid data leakage.\n"
                "- Splits are chronological, never shuffled."
            )

    if coll_df is not None:
        st.markdown("**Collection summary**")
        st.dataframe(coll_df, width="stretch", hide_index=True)
    if eda_df is not None:
        st.markdown("**EDA summary**")
        st.dataframe(eda_df, width="stretch", hide_index=True)

    c_lim, c_team = st.columns(2)
    with c_lim:
        with st.container(border=True):
            st.markdown("**Limitations**")
            st.write(
                "- Sudden news or events often spike with no prior signal.\n"
                "- Only ~1 year of data on 20 topics.\n"
                "- Hacker News counts are an incomplete proxy and miss deleted stories.\n"
                "- Bot traffic counted as human can create fake spikes.\n"
                "- Small test set (22 actual spikes)."
            )
    with c_team:
        with st.container(border=True):
            st.markdown("**Team**")
            st.write(
                "- **Muhammad Hasnaat (999):** frontend, deployment, collection & integration pipeline\n"
                "- **Muhammad Ahmed (976):** data collection, cleaning, FastAPI backend\n"
                "- **Hafsa Imran Butt (984):** EDA, model training, tuning, testing"
            )
            st.caption("github.com/Hasnaat-Dev/The-Internets-memory")


def main():
    add_styles()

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

    with st.sidebar:
        st.markdown(
            '<div class="sidebar-title">🧠 The Internet\'s Memory</div>'
            '<div class="sidebar-sub">CS4135 Data Science Project</div>',
            unsafe_allow_html=True,
        )
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        status = "🟢 Model loaded (Random Forest)" if model is not None else "🔴 Model unavailable"
        st.markdown(f'<div class="status-line">{status}</div>', unsafe_allow_html=True)

    if page in ("Overview", "Attention Analytics") and (wsa_df is None or wsa_df.empty):
        st.error(wsa_err or "Analytics dataset is missing or empty.")
        return

    if page == "Overview":
        show_overview(summarize_spikes(wsa_df), hn_df, tuned_df)
    elif page == "Attention Analytics":
        show_analytics(wsa_df, hn_df)
    elif page == "Spike Prediction":
        show_prediction(model, model_err, mr_df)
    elif page == "Model Performance":
        show_model_performance(model, tuned_df, ba_df, scaling_df, test_df)
    elif page == "About the Project":
        show_about(model, coll_df, eda_df)

    st.markdown(
        '<div class="footer-bar"><span><strong>The Internet\'s Memory</strong></span>'
        "<span>CS4135 · UMT Lahore</span></div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
