import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for Streamlit Cloud

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Green Taxi Fare Predictor",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── SIDEBAR ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚕 Green Taxi PA")
    st.caption("Predictive Analytics · AY 2024–25")
    st.markdown("---")
    uploaded = st.file_uploader("Upload `.parquet` file", type=["parquet"])
    st.markdown("---")
    section = st.radio("Navigate", [
        "📋 Overview", "🔍 EDA", "🤖 Model Training", "📊 Results", "🔮 Predict Fare"
    ])
    st.markdown("---")
    st.markdown("**Dataset:** NYC Green Taxi Mar 2023  \n**Target:** `total_amount`  \n**Best Model:** Gradient Boosting (R²=0.9968)")

# ── COLOR PALETTE (LIGHT MODE) ────────────────────────────────────────────────
BG          = "#f6f8fa"
SURFACE     = "#ffffff"
SURFACE2    = "#eaeef2"
BORDER      = "#d0d7de"
TEXT        = "#1f2328"
TEXT_MUTED  = "#57606a"
ACCENT      = "#0969da"
GREEN       = "#1a7f37"
RED         = "#cf222e"
ORANGE      = "#bc4c00"
PURPLE      = "#8250df"
YELLOW      = "#9a6700"
GRID        = "#d8dee4"
PLOT_BG     = "#f6f8fa"
PLOT_FACE   = "#ffffff"

# ── MATPLOTLIB THEME ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": PLOT_FACE,
    "axes.facecolor":   PLOT_BG,
    "axes.edgecolor":   BORDER,
    "axes.labelcolor":  TEXT_MUTED,
    "xtick.color":      TEXT_MUTED,
    "ytick.color":      TEXT_MUTED,
    "text.color":       TEXT,
    "grid.color":       GRID,
    "grid.linewidth":   0.6,
    "font.family":      "DejaVu Sans",
    "axes.titlecolor":  TEXT,
    "legend.facecolor": SURFACE,
    "legend.edgecolor": BORDER,
})

# ── DYNAMIC CSS ───────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

* {{ box-sizing: border-box; }}
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif !important; }}

/* ── APP BACKGROUND ── */
.stApp {{
    background-color: {BG} !important;
    color: {TEXT} !important;
}}
.main .block-container {{
    background-color: {BG};
    padding-top: 1rem;
}}

/* ── SIDEBAR ── */
section[data-testid="stSidebar"] {{
    background-color: {SURFACE} !important;
    border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] * {{
    color: {TEXT} !important;
}}
section[data-testid="stSidebar"] .stRadio label {{
    color: {TEXT} !important;
}}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] small {{
    color: {TEXT_MUTED} !important;
}}
section[data-testid="stSidebar"] strong {{
    color: {TEXT} !important;
}}

/* ── GENERAL TEXT ── */
p, span, li, td, th {{ color: {TEXT} !important; }}
h1, h2, h3, h4, h5 {{ color: {TEXT} !important; }}
label {{ color: {TEXT} !important; }}
.stMarkdown p {{ color: {TEXT} !important; }}

/* ── METRIC CARD ── */
.mc {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 22px 16px;
    text-align: center;
    margin: 4px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    transition: transform 0.15s;
}}
.mc:hover {{ transform: translateY(-2px); }}
.mc-label {{
    color: {ACCENT};
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    margin: 0 0 10px;
}}
.mc-val {{
    color: {GREEN};
    font-size: 28px;
    font-weight: 700;
    font-family: 'Space Mono', monospace;
    line-height: 1.1;
}}
.mc-sub {{
    color: {TEXT_MUTED};
    font-size: 11px;
    margin-top: 5px;
}}

/* ── SECTION HEADER ── */
.shdr {{
    background: linear-gradient(90deg, {ACCENT}18, transparent);
    border-left: 3px solid {ACCENT};
    padding: 10px 18px;
    border-radius: 0 10px 10px 0;
    margin: 28px 0 16px;
}}
.shdr-title {{
    color: {ACCENT};
    margin: 0;
    font-size: 17px;
    font-weight: 600;
    font-family: 'Space Mono', monospace;
}}

/* ── MODEL ROWS ── */
.mrow {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 13px 20px;
    margin: 5px 0;
    display: flex;
    align-items: center;
    gap: 12px;
}}
.mrow-best  {{ border-color: {GREEN}; background: #dafbe1; }}
.mrow-worst {{ border-color: {RED};   background: #ffebe9; }}
.mrow-badge {{
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 20px;
    white-space: nowrap;
}}
.badge-best  {{ background:{GREEN}22; color:{GREEN}; border:1px solid {GREEN}44; }}
.badge-worst {{ background:{RED}22;   color:{RED};   border:1px solid {RED}44; }}
.badge-num   {{ background:{ACCENT}22; color:{ACCENT}; border:1px solid {ACCENT}44; }}
.mrow-name {{ color:{TEXT}; font-weight:600; flex:1; }}
.mrow-stats {{ color:{TEXT_MUTED}; font-size:13px; font-family:'Space Mono',monospace; }}
.mrow-r2   {{ color:{GREEN}; font-weight:600; }}
.mrow-rmse {{ color:{ACCENT}; font-weight:600; }}

/* ── DATAFRAME ── */
.stDataFrame {{ border-radius: 10px; overflow: hidden; }}
[data-testid="stDataFrameResizable"] {{
    background: {SURFACE} !important;
}}

/* ── INPUTS ── */
.stTextInput input, .stNumberInput input, .stSelectbox select {{
    background: {SURFACE2} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 8px !important;
}}
.stSlider [data-baseweb="slider"] {{ background: {BORDER}; }}
.stMultiSelect [data-baseweb="tag"] {{ background: {ACCENT}22; }}

/* ── BUTTON ── */
.stButton > button {{
    background: linear-gradient(135deg, #1a7f37, #2da44e) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 9px 20px !important;
    font-weight: 600 !important;
    transition: opacity 0.2s !important;
}}
.stButton > button:hover {{ opacity: 0.85 !important; }}

/* ── ALERTS ── */
.stInfo    {{ background: {ACCENT}15 !important; border-color: {ACCENT} !important; color: {TEXT} !important; }}
.stSuccess {{ background: {GREEN}15 !important; border-color: {GREEN} !important; color: {TEXT} !important; }}
.stError   {{ background: {RED}15   !important; border-color: {RED}   !important; color: {TEXT} !important; }}

/* ── RADIO / CHECKBOX ── */
.stRadio label span {{ color: {TEXT} !important; }}

/* ── HEADER BOX ── */
.app-header {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 28px 24px 20px;
    text-align: center;
    margin-bottom: 24px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}}
.app-header h1 {{
    color: {ACCENT} !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 30px;
    margin: 0 0 8px;
}}
.app-header p {{ color: {TEXT_MUTED} !important; margin: 0; font-size: 14px; }}

/* ── TABS if used ── */
.stTabs [data-baseweb="tab"] {{ color: {TEXT_MUTED} !important; }}
.stTabs [aria-selected="true"] {{ color: {ACCENT} !important; border-bottom-color: {ACCENT} !important; }}
</style>
""", unsafe_allow_html=True)

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="app-header">
  <h1>🚕 Green Taxi Fare Predictor</h1>
  <p>NYC Green Taxi · March 2023 · Total Fare Prediction using Machine Learning</p>
</div>
""", unsafe_allow_html=True)

def shdr(title):
    st.markdown(f'<div class="shdr"><p class="shdr-title">{title}</p></div>', unsafe_allow_html=True)

def metric_card(col, label, value, sub):
    col.markdown(f"""
    <div class="mc">
        <div class="mc-label">{label}</div>
        <div class="mc-val">{value}</div>
        <div class="mc-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)

# ── GUARD ─────────────────────────────────────────────────────────────────────
if uploaded is None:
    st.info("👈  Upload your `.parquet` file from the sidebar to begin.")
    st.markdown(f"""
<div style="background:{SURFACE};border:1px solid {BORDER};border-radius:14px;padding:24px;margin-top:8px;">
<h3 style="color:{ACCENT};font-family:'Space Mono',monospace;margin-top:0;">What this app covers</h3>
<ol style="color:{TEXT};line-height:2.1;">
  <li><b>Overview</b> – Dataset shape, sample rows, missing values, column types</li>
  <li><b>EDA</b> – Trip distance distribution, hourly & weekly patterns, correlation heatmap</li>
  <li><b>Model Training</b> – Train up to 7 ML models with adjustable sample sizes</li>
  <li><b>Results</b> – Ranked comparison table + R²/RMSE bar charts</li>
  <li><b>Predict Fare</b> – Enter trip details and get an instant fare estimate</li>
</ol>
<p style="color:{TEXT_MUTED};margin:0;font-size:13px;">Toggle 🌙/☀️ in the sidebar to switch between dark and light themes.</p>
</div>
""", unsafe_allow_html=True)
    st.stop()

# ── DATA LOADING ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(fb):
    import io
    df = pd.read_parquet(io.BytesIO(fb))
    for col in ["lpep_pickup_datetime", "lpep_dropoff_datetime"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    if "lpep_pickup_datetime" in df.columns and "lpep_dropoff_datetime" in df.columns:
        df["trip_duration"] = (df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]).dt.total_seconds() / 60
        df["hour"]    = df["lpep_dropoff_datetime"].dt.hour
        df["weekday"] = df["lpep_dropoff_datetime"].dt.day_name()
    null_cols = [c for c in df.columns if df[c].isna().all()]
    df.drop(columns=null_cols, inplace=True)
    dt_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns.tolist()
    df.drop(columns=dt_cols, inplace=True, errors="ignore")
    for col in df.select_dtypes(include="number").columns:
        if df[col].isna().any():
            df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include="object").columns:
        if df[col].isna().any():
            df[col].fillna(df[col].mode()[0], inplace=True)
    if "total_amount" in df.columns:
        df = df[(df["total_amount"] > 0) & (df["total_amount"] < 300)]
    return df, null_cols

with st.spinner("Loading & preprocessing data…"):
    raw_bytes = uploaded.read()
    df, dropped_null = load_data(raw_bytes)

# helper: fig setup
def make_fig(w=14, h=4.5):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(PLOT_FACE)
    ax.set_facecolor(PLOT_BG)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
    return fig, ax

def make_figs(rows, cols, w=14, h=4.5):
    fig, axes = plt.subplots(rows, cols, figsize=(w, h))
    fig.patch.set_facecolor(PLOT_FACE)
    for ax in (axes.flat if hasattr(axes, "flat") else [axes]):
        ax.set_facecolor(PLOT_BG)
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER)
    return fig, axes

# ═════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if section == "📋 Overview":
    shdr("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "TOTAL RECORDS",  f"{len(df):,}", "after filtering")
    metric_card(c2, "FEATURES",       str(df.shape[1]), "columns")
    metric_card(c3, "AVG FARE",       f"${df['total_amount'].mean():.2f}" if "total_amount" in df.columns else "N/A", "mean fare")
    metric_card(c4, "MAX FARE",       f"${df['total_amount'].max():.2f}"  if "total_amount" in df.columns else "N/A", "max fare")

    shdr("Sample Data — First 10 Rows")
    st.dataframe(df.head(10), use_container_width=True)

    shdr("Missing Values")
    miss = df.isna().sum()
    miss = miss[miss > 0].reset_index()
    miss.columns = ["Column", "Missing Count"]
    miss["% Missing"] = (miss["Missing Count"] / len(df) * 100).round(2)
    if len(miss):
        st.dataframe(miss, use_container_width=True)
    else:
        st.success("✅ No missing values remaining after preprocessing.")
    if dropped_null:
        st.info(f"🗑️ Dropped {len(dropped_null)} fully-null column(s): `{'`, `'.join(dropped_null)}`")

    shdr("Column Types")
    dtypes_df = df.dtypes.reset_index()
    dtypes_df.columns = ["Feature", "Dtype"]
    dtypes_df["Category"] = dtypes_df["Dtype"].apply(
        lambda x: "🔢 Numeric" if np.issubdtype(x, np.number) else "🔤 Categorical"
    )
    st.dataframe(dtypes_df, use_container_width=True)

    shdr("Target Variable Summary — total_amount")
    if "total_amount" in df.columns:
        ta = df["total_amount"]
        s1, s2, s3, s4, s5 = st.columns(5)
        metric_card(s1, "MEAN",   f"${ta.mean():.2f}",   "average fare")
        metric_card(s2, "MEDIAN", f"${ta.median():.2f}", "median fare")
        metric_card(s3, "STD",    f"${ta.std():.2f}",    "std deviation")
        metric_card(s4, "MIN",    f"${ta.min():.2f}",    "minimum")
        metric_card(s5, "MAX",    f"${ta.max():.2f}",    "maximum")

# ═════════════════════════════════════════════════════════════════════════════
# EDA
# ═════════════════════════════════════════════════════════════════════════════
elif section == "🔍 EDA":
    shdr("Exploratory Data Analysis")

    # Trip Distance Distribution
    if "trip_distance" in df.columns:
        st.markdown(f"#### 3.1 — Trip Distance Distribution")
        fig, axes = make_figs(1, 3, 16, 4.5)
        dist = df["trip_distance"].clip(upper=30)

        axes[0].hist(dist, bins=60, color=ACCENT, edgecolor="none", alpha=0.85)
        axes[0].set_title("Histogram", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Miles"); axes[0].grid(axis="y", alpha=0.5)

        bp = axes[1].boxplot(dist, patch_artist=True, vert=True,
            boxprops=dict(facecolor=ACCENT+"44", color=ACCENT),
            medianprops=dict(color=GREEN, linewidth=2.5),
            whiskerprops=dict(color=ACCENT), capprops=dict(color=ACCENT),
            flierprops=dict(marker=".", color=RED, alpha=0.3, markersize=3))
        axes[1].set_title("Boxplot", fontsize=12, fontweight="bold"); axes[1].set_ylabel("Miles")

        dist.plot.kde(ax=axes[2], color=ACCENT, linewidth=2)
        axes[2].fill_between(np.linspace(0, 30, 300), [0]*300, color=ACCENT, alpha=0.12)
        axes[2].set_title("KDE Density", fontsize=12, fontweight="bold"); axes[2].set_xlabel("Miles")
        axes[2].set_ylim(bottom=0)

        fig.tight_layout(pad=2); st.pyplot(fig); plt.close()

        c1, c2, c3, c4 = st.columns(4)
        metric_card(c1, "MEAN",   f"{df['trip_distance'].mean():.2f} mi", "average")
        metric_card(c2, "MEDIAN", f"{df['trip_distance'].median():.2f} mi", "median")
        metric_card(c3, "STD",    f"{df['trip_distance'].std():.2f} mi", "spread")
        metric_card(c4, "MAX",    f"{df['trip_distance'].max():.2f} mi", "longest trip")

    # Hourly
    if "hour" in df.columns and "trip_distance" in df.columns:
        st.markdown("#### 3.2 — Average Trip Distance by Hour of Day")
        hourly = df.groupby("hour")["trip_distance"].mean().reset_index()
        fig, ax = make_fig(14, 4)
        bars = ax.bar(hourly["hour"], hourly["trip_distance"], color=ACCENT, alpha=0.82, width=0.75, zorder=3)
        ax.set_xlabel("Hour of Day"); ax.set_ylabel("Avg Distance (miles)")
        ax.set_title("Average Trip Distance by Hour of Day", fontsize=13, fontweight="bold")
        ax.set_xticks(range(24)); ax.grid(axis="y", alpha=0.5, zorder=0)
        # Highlight overnight/early morning
        for bar, h in zip(bars, hourly["hour"]):
            if h < 6:
                bar.set_color(ORANGE); bar.set_alpha(0.85)
        fig.tight_layout(); st.pyplot(fig); plt.close()
        st.caption(f"🟠 Orange bars = early morning hours (0–5 AM) — longer trips")

    # Weekly
    if "weekday" in df.columns and "trip_distance" in df.columns:
        st.markdown("#### 3.3 — Average Trip Distance by Day of Week")
        order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        weekly = df.groupby("weekday")["trip_distance"].mean().reindex(order).reset_index()
        fig, ax = make_fig(10, 4)
        colors_w = [GREEN if d in ["Saturday","Sunday"] else ACCENT for d in weekly["weekday"]]
        ax.bar(weekly["weekday"], weekly["trip_distance"], color=colors_w, alpha=0.85, zorder=3)
        ax.set_xlabel("Day of Week"); ax.set_ylabel("Avg Distance (miles)")
        ax.set_title("Average Trip Distance by Day of Week", fontsize=13, fontweight="bold")
        ax.grid(axis="y", alpha=0.5, zorder=0)
        fig.tight_layout(); st.pyplot(fig); plt.close()
        st.caption(f"🟢 Green = Weekends — longer leisure trips on average")

    # Correlation Heatmap
    st.markdown("#### 3.4 — Correlation Heatmap")
    pref = ["total_amount","fare_amount","trip_distance","tip_amount","tolls_amount",
            "trip_duration","extra","mta_tax","improvement_surcharge","congestion_surcharge","passenger_count"]
    hm = [c for c in pref if c in df.columns]
    if len(hm) < 4:
        hm = df.select_dtypes(include="number").columns[:12].tolist()
    corr = df[hm].corr()
    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor(PLOT_FACE); ax.set_facecolor(PLOT_BG)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 20, as_cmap=True) if DARK else "RdYlGn"
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", ax=ax, cmap=cmap,
                linewidths=0.5, linecolor=BG,
                annot_kws={"size": 9, "color": TEXT},
                cbar_kws={"shrink": 0.8})
    ax.set_title("Pearson Correlation Heatmap", fontsize=13, fontweight="bold", pad=14, color=TEXT)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", color=TEXT_MUTED)
    plt.setp(ax.get_yticklabels(), rotation=0, color=TEXT_MUTED)
    fig.tight_layout(); st.pyplot(fig); plt.close()

    # Total Amount Distribution
    if "total_amount" in df.columns:
        st.markdown("#### Target Variable — `total_amount` Distribution")
        fig, ax = make_fig(13, 4)
        ax.hist(df["total_amount"].clip(upper=100), bins=80, color=GREEN, edgecolor="none", alpha=0.82, zorder=3)
        ax.set_xlabel("Total Amount (USD)"); ax.set_ylabel("Frequency")
        ax.set_title("Distribution of Total Fare Amount", fontsize=13, fontweight="bold")
        ax.grid(axis="y", alpha=0.5, zorder=0)
        fig.tight_layout(); st.pyplot(fig); plt.close()

# ═════════════════════════════════════════════════════════════════════════════
# MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════════════
elif section == "🤖 Model Training":
    shdr("Model Training Configuration")
    if "total_amount" not in df.columns:
        st.error("`total_amount` column not found in dataset."); st.stop()

    st.markdown(f"<p style='color:{TEXT_MUTED};'>Configure sample sizes and select models to train.</p>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    train_sz = col1.slider("Training samples", 1000, min(20000, int(len(df)*0.9)), 10000, 500)
    test_sz  = col2.slider("Test samples",      200,  min(5000,  int(len(df)*0.1)), 2000,  100)

    models_sel = st.multiselect("Select models to train", [
        "Linear Regression", "Decision Tree", "Random Forest",
        "Gradient Boosting", "KNN", "SVR", "MLP Regressor"
    ], default=["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting"])

    # Info cards about each selected model
    MODEL_DESC = {
        "Linear Regression": ("Baseline linear model", "Fast, interpretable"),
        "Decision Tree":     ("Hierarchical splits",   "Non-linear, no scaling"),
        "Random Forest":     ("Bagging ensemble",      "Robust, feature importance"),
        "Gradient Boosting": ("Boosting ensemble ★",   "Best accuracy on tabular"),
        "KNN":               ("Instance-based",        "Sensitive to dimensionality"),
        "SVR":               ("Kernel-based SVM",      "Needs hyperparameter tuning"),
        "MLP Regressor":     ("Neural network",        "Universal approximator"),
    }
    if models_sel:
        cols = st.columns(min(len(models_sel), 4))
        for i, m in enumerate(models_sel):
            desc, strength = MODEL_DESC[m]
            cols[i % 4].markdown(f"""
            <div class="mc" style="margin:4px 0;">
                <div class="mc-label">{m}</div>
                <div style="color:{TEXT};font-size:12px;font-weight:500;">{desc}</div>
                <div class="mc-sub">{strength}</div>
            </div>""", unsafe_allow_html=True)

    if st.button("🚀 Train Selected Models"):
        with st.spinner("Preparing features…"):
            cat_cols = df.select_dtypes(include="object").columns.tolist()
            df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=True)
            X = df_enc.drop(columns=["total_amount"], errors="ignore").select_dtypes(include="number")
            y = df_enc["total_amount"]
            total_need = train_sz + test_sz
            if total_need > len(X):
                st.error(f"Need {total_need} rows but dataset has only {len(X)}. Reduce sample sizes."); st.stop()
            idx = np.random.choice(len(X), total_need, replace=False)
            Xs, ys = X.iloc[idx], y.iloc[idx]
            Xtr, Xte = Xs.iloc[:train_sz], Xs.iloc[train_sz:]
            ytr, yte = ys.iloc[:train_sz], ys.iloc[train_sz:]
            sc = StandardScaler()
            Xtr_sc = sc.fit_transform(Xtr); Xte_sc = sc.transform(Xte)

        MODEL_MAP = {
            "Linear Regression": (LinearRegression(), True),
            "Decision Tree":     (DecisionTreeRegressor(max_depth=10, random_state=42), False),
            "Random Forest":     (RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1), False),
            "Gradient Boosting": (GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42), False),
            "KNN":               (KNeighborsRegressor(n_neighbors=5, n_jobs=-1), True),
            "SVR":               (SVR(kernel="rbf", C=1.0, epsilon=0.1), True),
            "MLP Regressor":     (MLPRegressor(hidden_layer_sizes=(100,50), max_iter=300, random_state=42), True),
        }

        results = []; prog = st.progress(0); status = st.empty()
        for i, name in enumerate(models_sel):
            status.markdown(f"<p style='color:{ACCENT};'>⚙️ Training <b>{name}</b>…</p>", unsafe_allow_html=True)
            model, scaled = MODEL_MAP[name]
            _Xtr = Xtr_sc if scaled else Xtr.values
            _Xte = Xte_sc if scaled else Xte.values
            model.fit(_Xtr, ytr)
            preds = model.predict(_Xte)
            rmse = np.sqrt(mean_squared_error(yte, preds))
            r2   = r2_score(yte, preds)
            results.append({"Model": name, "RMSE": round(rmse, 4), "R²": round(r2, 4)})
            prog.progress((i+1) / len(models_sel))

        status.markdown(f"<p style='color:{GREEN};'>✅ Training complete! Go to 📊 Results.</p>", unsafe_allow_html=True)
        rdf = pd.DataFrame(results).sort_values("R²", ascending=False).reset_index(drop=True)
        rdf.index += 1
        st.session_state["results_df"] = rdf
        st.dataframe(rdf, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# RESULTS
# ═════════════════════════════════════════════════════════════════════════════
elif section == "📊 Results":
    shdr("Model Performance Results")

    if "results_df" in st.session_state:
        rdf = st.session_state["results_df"]
        st.info("Showing results from your trained models.")
    else:
        rdf = pd.DataFrame({
            "Model": ["Gradient Boosting","Random Forest","Decision Tree",
                      "Linear Regression","MLP Regressor","KNN","SVR"],
            "RMSE":  [0.9025, 0.9860, 1.0873, 2.1266, 3.1979, 3.7534, 13.9162],
            "R²":    [0.9968, 0.9962, 0.9954, 0.9793, 0.9535, 0.9351, -0.0003],
        })
        st.info("Showing report baseline results. Train models in 🤖 Model Training for your dataset's numbers.")

    # Summary metrics
    best = rdf.iloc[0]
    c1, c2, c3 = st.columns(3)
    metric_card(c1, "BEST MODEL",    best["Model"],         "highest R²")
    metric_card(c2, "BEST R²",       f"{best['R²']:.4f}",   "coefficient of determination")
    metric_card(c3, "BEST RMSE",     f"${best['RMSE']:.4f}", "root mean squared error")

    shdr("Ranked Model Comparison")
    for i, (_, row) in enumerate(rdf.iterrows()):
        if i == 0:
            cls, badge_cls, badge = "mrow mrow-best", "badge-best", "★ BEST"
        elif row["R²"] < 0:
            cls, badge_cls, badge = "mrow mrow-worst", "badge-worst", "✗ WORST"
        else:
            cls, badge_cls, badge = "mrow", "badge-num", f"#{i+1}"

        st.markdown(f"""
        <div class="{cls}">
          <span class="mrow-badge {badge_cls}">{badge}</span>
          <span class="mrow-name">{row['Model']}</span>
          <span class="mrow-stats">
            <span class="mrow-r2">R² = {row['R²']:.4f}</span>
            &nbsp;&nbsp;|&nbsp;&nbsp;
            <span class="mrow-rmse">RMSE = ${row['RMSE']:.4f}</span>
          </span>
        </div>""", unsafe_allow_html=True)

    shdr("Visual Comparison")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(PLOT_FACE)
    for ax in [ax1, ax2]:
        ax.set_facecolor(PLOT_BG)
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

    bar_colors = [GREEN if i == 0 else (RED if v < 0 else ACCENT)
                  for i, v in enumerate(rdf["R²"])]

    ax1.barh(rdf["Model"][::-1], rdf["R²"][::-1], color=bar_colors[::-1], alpha=0.87, zorder=3)
    ax1.set_xlabel("R² Score (higher = better)", color=TEXT_MUTED)
    ax1.set_title("R² Score by Model", fontweight="bold", fontsize=12)
    ax1.axvline(0, color=RED, linewidth=1, linestyle="--", alpha=0.7)
    ax1.grid(axis="x", alpha=0.5, zorder=0)
    ax1.tick_params(colors=TEXT_MUTED)

    ax2.barh(rdf["Model"][::-1], rdf["RMSE"][::-1], color=bar_colors[::-1], alpha=0.87, zorder=3)
    ax2.set_xlabel("RMSE in USD (lower = better)", color=TEXT_MUTED)
    ax2.set_title("RMSE by Model", fontweight="bold", fontsize=12)
    ax2.grid(axis="x", alpha=0.5, zorder=0)
    ax2.tick_params(colors=TEXT_MUTED)

    fig.tight_layout(pad=2); st.pyplot(fig); plt.close()

    shdr("Key Takeaways")
    for emoji, text in [
        ("🥇", f"**Gradient Boosting** — best performer (R²=0.9968, RMSE=0.9025). Sequential error-correction captures layered fare structure."),
        ("🥈", f"**Random Forest** — close second (R²=0.9962). Robust and production-ready."),
        ("⚠️", f"**SVR** — negative R² with default settings. Needs GridSearchCV tuning of C, epsilon, and kernel."),
        ("💡", f"**Temporal features** (trip_duration, hour, weekday) add significant predictive signal beyond raw columns."),
    ]:
        st.markdown(f"""
        <div class="mrow" style="margin:6px 0;">
          <span style="font-size:20px;">{emoji}</span>
          <span style="color:{TEXT};">{text}</span>
        </div>""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PREDICT FARE
# ═════════════════════════════════════════════════════════════════════════════
elif section == "🔮 Predict Fare":
    shdr("Predict a Trip Fare")
    st.markdown(f"<p style='color:{TEXT_MUTED};'>Rule-based estimate using official NYC Green Taxi fare structure. "
                f"Train models in 🤖 for ML-based predictions.</p>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background:{SURFACE};border:1px solid {BORDER};border-radius:12px;padding:16px 20px;margin-bottom:16px;">
    <b style="color:{ACCENT};">NYC Green Taxi Base Fare Structure</b><br>
    <span style="color:{TEXT_MUTED};font-size:13px;">
    Initial charge: $3.00 · Per mile: $2.50 (Standard) / $6.50 (JFK/Newark) ·
    MTA Tax: $0.50 · Improvement: $0.30 · Congestion: $2.75 (Manhattan)
    </span>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        trip_distance = st.number_input("Trip Distance (miles)", 0.1, 50.0, 2.5, 0.1)
        hour = st.slider("Pickup Hour (0 = midnight, 23 = 11 PM)", 0, 23, 14)
        payment_type = st.selectbox("Payment Type", ["Credit Card", "Cash", "No Charge", "Dispute"])
        rate_code = st.selectbox("Rate Code", ["Standard", "JFK", "Newark", "Nassau/Westchester", "Negotiated", "Group Ride"])
    with col2:
        tip_pct = st.slider("Expected Tip % (card payments only)", 0, 30, 15)
        tolls = st.number_input("Tolls Amount ($)", 0.0, 20.0, 0.0, 0.5)
        passenger_count = st.selectbox("Number of Passengers", [1, 2, 3, 4, 5, 6])
        weekday = st.selectbox("Day of Week", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])

    if st.button("💰 Estimate Fare"):
        per_mile = 2.50 if rate_code == "Standard" else (6.50 if rate_code in ["JFK", "Newark"] else 2.50)
        fare   = 3.00 + trip_distance * per_mile
        extra  = 1.00 if 16 <= hour < 20 else (0.50 if hour in [0,1,2,3,4,5] else 0.0)
        mta    = 0.50
        imp    = 0.30
        cong   = 2.75 if rate_code == "Standard" else 0.0
        tip    = fare * (tip_pct / 100) if payment_type == "Credit Card" else 0.0
        total  = fare + extra + mta + imp + cong + tolls + tip

        st.markdown("---")
        shdr("Estimated Fare Breakdown")
        c1, c2, c3, c4 = st.columns(4)
        metric_card(c1, "BASE FARE",  f"${fare:.2f}",               "meter fare")
        metric_card(c2, "SURCHARGES", f"${extra+mta+imp+cong:.2f}", "extra fees")
        metric_card(c3, "TIP",        f"${tip:.2f}",                 f"{tip_pct}% gratuity")
        metric_card(c4, "TOTAL FARE", f"${total:.2f}",               "estimated total")

        bd = pd.DataFrame({
            "Component": ["Base Fare","Rush Hour Extra","MTA Tax","Improvement","Congestion","Tolls","Tip"],
            "Amount ($)": [fare, extra, mta, imp, cong, tolls, tip]
        })

        fig, ax = make_fig(11, 4)
        palette = [ACCENT, ORANGE, PURPLE, GREEN, YELLOW, RED, GREEN]
        bars = ax.barh(bd["Component"][::-1], bd["Amount ($)"][::-1],
                       color=palette, alpha=0.87, zorder=3)
        # Add value labels
        for bar, val in zip(bars, bd["Amount ($)"][::-1]):
            if val > 0:
                ax.text(val + 0.05, bar.get_y() + bar.get_height()/2,
                        f"${val:.2f}", va="center", color=TEXT, fontsize=10)
        ax.set_xlabel("Amount (USD)", color=TEXT_MUTED)
        ax.set_title("Fare Component Breakdown", fontweight="bold", fontsize=13)
        ax.grid(axis="x", alpha=0.5, zorder=0); ax.set_xlim(right=max(bd["Amount ($)"]) * 1.18)
        fig.tight_layout(); st.pyplot(fig); plt.close()

        st.caption("⚠️ This is an approximation based on NYC Green Taxi official fare rules. Actual metered fares may vary.")