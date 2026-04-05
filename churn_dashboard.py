"""
ChurnIQ — Predictive Churn Intelligence Dashboard
European Bank Customer Churn Analysis · 2025
================================================
Requirements:
    pip install streamlit pandas numpy scikit-learn plotly

Run:
    streamlit run churn_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnIQ · Bank Churn Intelligence",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# THEME & GLOBAL CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Root Variables ── */
:root {
    --bg:       #07070B;
    --surface:  #0D0D14;
    --raised:   #111119;
    --overlay:  #16161F;
    --accent:   #3B6EF5;
    --success:  #10C983;
    --danger:   #F5416B;
    --warn:     #F5A623;
    --purple:   #8B7CF8;
    --t1:       #EEEEF5;
    --t2:       #8888A8;
    --t3:       #44445A;
    --line:     rgba(255,255,255,0.06);
}

/* ── App Shell ── */
.stApp { background: var(--bg) !important; }
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--line) !important;
}
[data-testid="stSidebar"] * { color: var(--t2) !important; }
.block-container { padding: 1.5rem 2rem !important; max-width: 100% !important; }

/* ── Metric Cards ── */
[data-testid="metric-container"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 16px 20px !important;
    position: relative;
    overflow: hidden;
}
[data-testid="metric-container"]::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
}
[data-testid="stMetricLabel"] { color: var(--t3) !important; font-size: 11px !important; letter-spacing: 1px; text-transform: uppercase; }
[data-testid="stMetricValue"] { color: var(--t1) !important; font-size: 28px !important; font-weight: 700 !important; }
[data-testid="stMetricDelta"] { font-size: 11px !important; }

/* ── Section Dividers ── */
hr { border: none; border-top: 1px solid var(--line) !important; margin: 1.5rem 0 !important; }

/* ── Card Container ── */
.kpi-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 20px 22px;
    margin-bottom: 14px;
}
.kpi-card-title {
    font-size: 10px; font-weight: 600;
    color: var(--t3); letter-spacing: 1.5px;
    text-transform: uppercase; margin-bottom: 8px;
    font-family: monospace;
}
.kpi-card-value {
    font-size: 32px; font-weight: 700;
    color: var(--t1); line-height: 1;
}
.kpi-card-sub { font-size: 11px; color: var(--t3); margin-top: 5px; }

/* ── Insight Block ── */
.insight {
    background: var(--raised);
    border: 1px solid var(--line);
    border-left: 3px solid var(--accent);
    border-radius: 8px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.insight.danger { border-left-color: var(--danger); }
.insight.success { border-left-color: var(--success); }
.insight.warn { border-left-color: var(--warn); }
.insight-title { font-size: 13px; font-weight: 600; color: var(--t1); margin-bottom: 5px; }
.insight-text { font-size: 12px; color: var(--t2); line-height: 1.6; }

/* ── Tab Styling ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-bottom: 1px solid var(--line) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--t2) !important;
    border: none !important;
    padding: 10px 20px !important;
    font-size: 13px !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 20px !important; }

/* ── Inputs ── */
.stSelectbox > div > div, .stNumberInput > div > div {
    background: var(--overlay) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    color: var(--t1) !important;
    border-radius: 6px !important;
}
.stSlider [data-baseweb="slider"] { padding: 0 !important; }
.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] { color: var(--t3) !important; font-size: 10px !important; }

/* ── Risk Badge ── */
.risk-badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 12px; font-weight: 600;
    margin-top: 4px;
}
.risk-high   { background: rgba(245,65,107,0.15); color: #F5416B; }
.risk-medium { background: rgba(245,166,35,0.15); color: #F5A623; }
.risk-low    { background: rgba(16,201,131,0.12); color: #10C983; }

/* ── Sidebar Header ── */
.sb-brand {
    font-size: 20px; font-weight: 800;
    color: var(--t1) !important; letter-spacing: -0.3px;
    margin-bottom: 2px;
}
.sb-sub {
    font-size: 10px; color: var(--t3) !important;
    letter-spacing: 1.5px; text-transform: uppercase;
}

/* ── Remove Streamlit Branding ── */
#MainMenu, footer, header { visibility: hidden !important; }
.stDeployButton { display: none !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# DATA LOADING & MODEL TRAINING
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_and_train():
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (accuracy_score, precision_score,
                                  recall_score, f1_score, roc_auc_score,
                                  confusion_matrix, roc_curve)

    # ── Load ──
    df = pd.read_csv("European_Bank__1_.csv")
    df_m = df.drop(["Year", "CustomerId", "Surname"], axis=1)
    df_enc = pd.get_dummies(df_m, columns=["Geography", "Gender"])

    # ── Feature Engineering ──
    df_enc["Balance_Salary_Ratio"]   = df_enc["Balance"] / (df_enc["EstimatedSalary"] + 1)
    df_enc["Age_Tenure_Interaction"] = df_enc["Age"] * df_enc["Tenure"]
    df_enc["Product_Activity"]       = df_enc["NumOfProducts"] * df_enc["IsActiveMember"]
    df_enc["Balance_Zero"]           = (df_enc["Balance"] == 0).astype(int)

    X = df_enc.drop("Exited", axis=1)
    y = df_enc["Exited"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }

    results, trained = {}, {}
    for name, mdl in models.items():
        Xtr = X_tr_sc if name == "Logistic Regression" else X_tr
        Xte = X_te_sc if name == "Logistic Regression" else X_te
        mdl.fit(Xtr, y_tr)
        yp = mdl.predict(Xte)
        ypr = mdl.predict_proba(Xte)[:, 1]
        results[name] = {
            "Accuracy":  round(accuracy_score(y_te, yp),  4),
            "Precision": round(precision_score(y_te, yp), 4),
            "Recall":    round(recall_score(y_te, yp),    4),
            "F1":        round(f1_score(y_te, yp),        4),
            "ROC-AUC":   round(roc_auc_score(y_te, ypr),  4),
        }
        trained[name] = (mdl, ypr)

    gb_mdl    = trained["Gradient Boosting"][0]
    rf_mdl    = trained["Random Forest"][0]
    feat_imp  = pd.Series(rf_mdl.feature_importances_, index=X.columns).sort_values(ascending=False)
    roc_data  = {n: roc_curve(y_te, d[1]) for n, d in trained.items()}
    conf_mats = {}
    for name, mdl in models.items():
        Xte = X_te_sc if name == "Logistic Regression" else X_te
        conf_mats[name] = confusion_matrix(y_te, mdl.predict(Xte))

    return df, X.columns.tolist(), results, gb_mdl, rf_mdl, feat_imp, roc_data, conf_mats, scaler, df_enc

@st.cache_data
def get_eda(df):
    eda = {
        "geo_churn":     df.groupby("Geography")["Exited"].mean().round(3),
        "gender_churn":  df.groupby("Gender")["Exited"].mean().round(3),
        "prod_churn":    df.groupby("NumOfProducts")["Exited"].mean().round(3),
        "active_churn":  df.groupby("IsActiveMember")["Exited"].mean().round(3),
        "age_churn":     df.groupby("Exited")["Age"].describe(),
        "bal_churn":     df.groupby("Exited")["Balance"].describe(),
        "cs_churn":      df.groupby("Exited")["CreditScore"].describe(),
    }
    return eda

# ─────────────────────────────────────────────────────────────
# PLOTLY CHART THEME
# ─────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="JetBrains Mono, monospace", color="#8888A8", size=11),
    margin=dict(l=10, r=10, t=30, b=10),
    showlegend=True,
    legend=dict(
        bgcolor="rgba(13,13,20,0.8)",
        bordercolor="rgba(255,255,255,0.06)",
        borderwidth=1,
        font=dict(size=11),
    ),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        zeroline=False,
        tickfont=dict(size=10),
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        zeroline=False,
        tickfont=dict(size=10),
    ),
)
COLORS = {
    "accent":  "#3B6EF5",
    "success": "#10C983",
    "danger":  "#F5416B",
    "warn":    "#F5A623",
    "purple":  "#8B7CF8",
    "t2":      "#8888A8",
}

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sb-brand">⬡ ChurnIQ</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-sub">Risk Intelligence Platform</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("**Navigation**")
    page = st.radio(
        label="",
        options=[
            "📊  Overview",
            "🔍  EDA Insights",
            "◈  Feature Analysis",
            "◎  Model Comparison",
            "⚡  Risk Calculator",
            "⇌  What-If Simulator",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown('<div class="kpi-card-title">Active Model</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="display:flex;align-items:center;gap:8px;padding:8px 10px;
         background:#111119;border:1px solid rgba(255,255,255,0.06);border-radius:6px">
      <div style="width:8px;height:8px;border-radius:50%;background:#10C983;
           box-shadow:0 0 6px #10C983;flex-shrink:0"></div>
      <div style="font-size:12px;color:#EEEEF5;font-weight:500">Gradient Boosting</div>
      <div style="font-family:monospace;font-size:11px;color:#10C983;margin-left:auto">0.870</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("European Bank · 2025 · n=10,000")
    st.caption("Internship: Skillfied Mentor")

# ─────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────
with st.spinner("Loading model…"):
    df, feat_cols, results, gb_mdl, rf_mdl, feat_imp, roc_data, conf_mats, scaler, df_enc = load_and_train()

eda = get_eda(df)
pg = page.split("  ")[1].strip()

# ═══════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════
if pg == "Overview":
    st.markdown("## Executive Overview")
    st.caption("European Retail Banking · Predictive Churn Intelligence · 2025 Cohort")
    st.markdown("---")

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Customers",  "10,000",  "2025 cohort")
    k2.metric("Churned",          "2,037",   "20.37% rate", delta_color="inverse")
    k3.metric("Retained",         "7,963",   "79.63% rate")
    k4.metric("Best Accuracy",    "87.1%",   "Gradient Boosting")
    k5.metric("ROC-AUC",          "0.870",   "Strong discrimination")
    st.markdown("---")

    c1, c2 = st.columns([1, 1.4])

    with c1:
        # Donut
        fig_donut = go.Figure(go.Pie(
            values=[2037, 7963],
            labels=["Churned", "Retained"],
            hole=0.65,
            marker_colors=[COLORS["danger"], COLORS["success"]],
            textinfo="label+percent",
            textfont=dict(size=12, color="#EEEEF5"),
            hovertemplate="%{label}: %{value:,}<extra></extra>",
        ))
        fig_donut.add_annotation(
            text="<b>20.4%</b><br><span style='font-size:10px'>Churn</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="#EEEEF5"),
        )
        fig_donut.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(text="Churn vs Retained Split", font=dict(size=12, color="#44445A"), x=0),
            height=280,
            legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

        # Imbalance info
        st.markdown("""
        <div class="kpi-card">
          <div class="kpi-card-title">Class Imbalance Ratio</div>
          <div class="kpi-card-value" style="color:#F5A623">3.91 : 1</div>
          <div class="kpi-card-sub">Stratified split applied to preserve class balance in train/test sets</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        # Geo churn bar
        geo = eda["geo_churn"].reset_index()
        geo.columns = ["Country", "Churn Rate"]
        geo["Churn %"] = (geo["Churn Rate"] * 100).round(1)
        fig_geo = px.bar(
            geo, x="Country", y="Churn %",
            color="Churn %",
            color_continuous_scale=[[0, COLORS["success"]], [0.5, COLORS["warn"]], [1, COLORS["danger"]]],
            text="Churn %",
            title="Churn Rate by Geography",
        )
        fig_geo.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside",
            textfont=dict(color="#EEEEF5", size=12),
        )
        fig_geo.update_layout(
            **PLOTLY_LAYOUT,
            height=220,
            coloraxis_showscale=False,
            title=dict(text="Churn Rate by Geography (%)", font=dict(size=12, color="#44445A"), x=0),
        )
        st.plotly_chart(fig_geo, use_container_width=True, config={"displayModeBar": False})

        # Product churn
        prod = eda["prod_churn"].reset_index()
        prod.columns = ["Products", "Churn Rate"]
        prod["Churn %"] = (prod["Churn Rate"] * 100).round(1)
        prod["Color"] = prod["Churn %"].apply(
            lambda x: COLORS["success"] if x < 15 else (COLORS["warn"] if x < 50 else COLORS["danger"]))
        fig_prod = px.bar(
            prod, x="Products", y="Churn %",
            color="Color", color_discrete_map="identity",
            text="Churn %",
            title="Churn Rate by # Products",
        )
        fig_prod.update_traces(texttemplate="%{text:.0f}%", textposition="outside",
                               textfont=dict(color="#EEEEF5", size=12))
        fig_prod.update_layout(
            **PLOTLY_LAYOUT,
            height=220,
            showlegend=False,
            title=dict(text="Churn Rate by Number of Products (%)", font=dict(size=12, color="#44445A"), x=0),
        )
        st.plotly_chart(fig_prod, use_container_width=True, config={"displayModeBar": False})

    st.markdown("---")
    st.markdown("##### Key Findings")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("""<div class="insight danger">
        <div class="insight-title">🚨 Over-Bundling Drives Churn</div>
        <div class="insight-text">3–4 products → 83–100% churn. Forced cross-selling creates dissatisfied customers. Two products is the retention sweet spot at just 7.6% churn.</div>
        </div>""", unsafe_allow_html=True)
    with r2:
        st.markdown("""<div class="insight warn">
        <div class="insight-title">🇩🇪 Germany: 2× Market Risk</div>
        <div class="insight-text">Germany shows 32.4% churn vs 16% elsewhere. This geographic disparity signals competitive pressure, pricing misalignment, or service quality issues in the German market.</div>
        </div>""", unsafe_allow_html=True)
    with r3:
        st.markdown("""<div class="insight success">
        <div class="insight-title">💰 Wealth ≠ Loyalty</div>
        <div class="insight-text">Churned customers hold €91K avg balance vs €72K retained — a 25% premium. High-value customers are actively at risk. Premium retention programs are mission-critical.</div>
        </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PAGE: EDA INSIGHTS
# ═══════════════════════════════════════════════════════════════
elif pg == "EDA Insights":
    st.markdown("## Exploratory Data Analysis")
    st.caption("Statistical profiling · Distribution analysis · Segment comparisons")
    st.markdown("---")

    t1, t2, t3 = st.tabs(["📊 Distributions", "🔬 Segment Comparison", "📋 Statistical Summary"])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            # Age distribution by churn
            fig_age = px.histogram(
                df, x="Age", color="Exited",
                barmode="overlay", nbins=30,
                color_discrete_map={0: COLORS["success"], 1: COLORS["danger"]},
                labels={"Exited": "Churned", "Age": "Customer Age"},
                title="Age Distribution: Churned vs Retained",
                opacity=0.75,
            )
            fig_age.update_layout(**PLOTLY_LAYOUT, height=300,
                title=dict(text="Age Distribution by Churn Status", font=dict(size=12, color="#44445A"), x=0))
            st.plotly_chart(fig_age, use_container_width=True, config={"displayModeBar": False})

        with c2:
            # Balance distribution
            fig_bal = px.histogram(
                df, x="Balance", color="Exited",
                barmode="overlay", nbins=30,
                color_discrete_map={0: COLORS["success"], 1: COLORS["danger"]},
                labels={"Exited": "Churned"},
                opacity=0.75,
            )
            fig_bal.update_layout(**PLOTLY_LAYOUT, height=300,
                title=dict(text="Balance Distribution by Churn Status", font=dict(size=12, color="#44445A"), x=0))
            st.plotly_chart(fig_bal, use_container_width=True, config={"displayModeBar": False})

        c3, c4 = st.columns(2)
        with c3:
            # Gender churn
            gender = eda["gender_churn"].reset_index()
            gender.columns = ["Gender", "Churn Rate"]
            gender["Churn %"] = (gender["Churn Rate"] * 100).round(1)
            fig_gen = px.bar(
                gender, x="Gender", y="Churn %",
                color="Gender",
                color_discrete_map={"Female": COLORS["warn"], "Male": COLORS["accent"]},
                text="Churn %",
            )
            fig_gen.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                                  textfont=dict(color="#EEEEF5", size=12))
            fig_gen.update_layout(**PLOTLY_LAYOUT, height=260,
                showlegend=False,
                title=dict(text="Churn Rate by Gender (%)", font=dict(size=12, color="#44445A"), x=0))
            st.plotly_chart(fig_gen, use_container_width=True, config={"displayModeBar": False})

        with c4:
            # Activity churn
            act = eda["active_churn"].reset_index()
            act.columns = ["IsActive", "Churn Rate"]
            act["Status"] = act["IsActive"].map({0: "Inactive", 1: "Active"})
            act["Churn %"] = (act["Churn Rate"] * 100).round(1)
            fig_act = px.bar(
                act, x="Status", y="Churn %",
                color="Status",
                color_discrete_map={"Inactive": COLORS["danger"], "Active": COLORS["success"]},
                text="Churn %",
            )
            fig_act.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                                  textfont=dict(color="#EEEEF5", size=12))
            fig_act.update_layout(**PLOTLY_LAYOUT, height=260,
                showlegend=False,
                title=dict(text="Churn Rate by Activity Status (%)", font=dict(size=12, color="#44445A"), x=0))
            st.plotly_chart(fig_act, use_container_width=True, config={"displayModeBar": False})

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            comp = df.groupby("Exited").agg(
                Avg_Age=("Age", "mean"),
                Avg_Balance=("Balance", "mean"),
                Avg_CreditScore=("CreditScore", "mean"),
                Avg_Tenure=("Tenure", "mean"),
            ).round(2).reset_index()
            comp["Segment"] = comp["Exited"].map({0: "Retained", 1: "Churned"})

            fig_box_age = px.box(
                df, x="Exited", y="Age",
                color="Exited",
                color_discrete_map={0: COLORS["success"], 1: COLORS["danger"]},
                points="outliers",
                labels={"Exited": "", "Age": "Age (years)"},
            )
            fig_box_age.update_xaxes(ticktext=["Retained", "Churned"], tickvals=[0, 1])
            fig_box_age.update_layout(**PLOTLY_LAYOUT, height=320,
                showlegend=False,
                title=dict(text="Age Distribution: Churned vs Retained", font=dict(size=12, color="#44445A"), x=0))
            st.plotly_chart(fig_box_age, use_container_width=True, config={"displayModeBar": False})

        with c2:
            fig_box_bal = px.box(
                df, x="Exited", y="Balance",
                color="Exited",
                color_discrete_map={0: COLORS["success"], 1: COLORS["danger"]},
                points="outliers",
                labels={"Exited": "", "Balance": "Account Balance (€)"},
            )
            fig_box_bal.update_xaxes(ticktext=["Retained", "Churned"], tickvals=[0, 1])
            fig_box_bal.update_layout(**PLOTLY_LAYOUT, height=320,
                showlegend=False,
                title=dict(text="Balance Distribution: Churned vs Retained", font=dict(size=12, color="#44445A"), x=0))
            st.plotly_chart(fig_box_bal, use_container_width=True, config={"displayModeBar": False})

        # Comparison table
        st.markdown("##### Segment Statistical Comparison")
        comp_df = df.groupby("Exited").agg(
            Count=("Age", "count"),
            Avg_Age=("Age", "mean"),
            Avg_Balance=("Balance", "mean"),
            Avg_CreditScore=("CreditScore", "mean"),
            Avg_Tenure=("Tenure", "mean"),
            Avg_Salary=("EstimatedSalary", "mean"),
        ).round(1).reset_index()
        comp_df["Segment"] = comp_df["Exited"].map({0: "Retained", 1: "Churned"})
        comp_df = comp_df.drop("Exited", axis=1).set_index("Segment")
        st.dataframe(comp_df, use_container_width=True)

    with t3:
        st.markdown("##### Full Dataset Statistical Profile")
        desc = df.drop(["Year", "CustomerId"], axis=1).describe().round(2)
        st.dataframe(desc, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Missing Values", "0", "100% complete")
        with c2:
            st.metric("Unique Customers", f"{df['CustomerId'].nunique():,}", "No duplicates")
        with c3:
            st.metric("Date Range", "2025", "Single year cohort")

# ═══════════════════════════════════════════════════════════════
# PAGE: FEATURE ANALYSIS
# ═══════════════════════════════════════════════════════════════
elif pg == "Feature Analysis":
    st.markdown("## Feature Analysis")
    st.caption("17 features including 4 engineered · Random Forest variable importance ranking")
    st.markdown("---")

    c1, c2 = st.columns([1.4, 1])

    with c1:
        fi = feat_imp.head(12).reset_index()
        fi.columns = ["Feature", "Importance"]
        fi["Importance %"] = (fi["Importance"] * 100).round(2)
        fi["Type"] = fi["Feature"].apply(
            lambda x: "Engineered" if x in
            ["Balance_Salary_Ratio", "Age_Tenure_Interaction", "Product_Activity", "Balance_Zero"]
            else "Raw"
        )
        fi["Color"] = fi["Type"].map({"Engineered": COLORS["warn"], "Raw": COLORS["accent"]})

        fig_fi = px.bar(
            fi[::-1], y="Feature", x="Importance %",
            color="Type",
            color_discrete_map={"Engineered": COLORS["warn"], "Raw": COLORS["accent"]},
            orientation="h",
            text="Importance %",
        )
        fig_fi.update_traces(texttemplate="%{text:.2f}%", textposition="outside",
                             textfont=dict(color="#EEEEF5", size=10))
        fig_fi.update_layout(
            **PLOTLY_LAYOUT,
            height=420,
            title=dict(text="Feature Importance — Random Forest (100 estimators)", font=dict(size=12, color="#44445A"), x=0),
            xaxis=dict(**PLOTLY_LAYOUT["xaxis"], title="Importance (%)"),
        )
        st.plotly_chart(fig_fi, use_container_width=True, config={"displayModeBar": False})

    with c2:
        st.markdown("##### Engineered Features")
        st.markdown("""<div class="insight">
        <div class="insight-title">Balance / Salary Ratio</div>
        <div class="insight-text"><code>balance ÷ estimated_salary</code><br>Captures wealth concentration. High ratios suggest bank-dependency correlating with churn sensitivity.</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("""<div class="insight warn">
        <div class="insight-title">Age × Tenure Interaction</div>
        <div class="insight-text"><code>age × tenure</code> — 9.57% RF importance<br>Older customers with short tenure show disproportionate churn risk — onboarding friction signal.</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("""<div class="insight" style="border-left-color:#8B7CF8">
        <div class="insight-title">Product × Activity Score</div>
        <div class="insight-text"><code>num_products × is_active</code><br>Engagement-adjusted utilization. Active + 2 products = strongest retention profile in dataset.</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("""<div class="insight success">
        <div class="insight-title">Zero Balance Flag</div>
        <div class="insight-text"><code>balance == 0 → binary</code><br>~29% zero balance. Credit-card-only users (lower churn) vs dormant accounts (higher churn).</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    # Correlation heatmap
    num_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
                "HasCrCard", "IsActiveMember", "EstimatedSalary", "Exited"]
    corr = df[num_cols].corr().round(3)
    fig_heat = px.imshow(
        corr,
        color_continuous_scale=[[0, COLORS["danger"]], [0.5, "#16161F"], [1, COLORS["accent"]]],
        zmin=-1, zmax=1,
        text_auto=True,
    )
    fig_heat.update_layout(
        **PLOTLY_LAYOUT,
        height=380,
        title=dict(text="Correlation Matrix — Numerical Features", font=dict(size=12, color="#44445A"), x=0),
    )
    st.plotly_chart(fig_heat, use_container_width=True, config={"displayModeBar": False})

# ═══════════════════════════════════════════════════════════════
# PAGE: MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════
elif pg == "Model Comparison":
    st.markdown("## Model Performance Comparison")
    st.caption("Stratified 80/20 train-test split · 4 models evaluated · Gradient Boosting selected")
    st.markdown("---")

    # Metrics table
    res_df = pd.DataFrame(results).T.reset_index()
    res_df.columns = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    res_df = res_df.sort_values("ROC-AUC", ascending=False)

    st.markdown("##### Evaluation Matrix  (test set n = 2,000)")
    st.dataframe(
        res_df.style.background_gradient(
            subset=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
            cmap="RdYlGn", vmin=0.1, vmax=0.95,
        ).format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]}),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        # ROC Curves
        fig_roc = go.Figure()
        colors_roc = [COLORS["accent"], COLORS["success"], COLORS["warn"], COLORS["purple"]]
        for (name, (fpr, tpr, _)), col in zip(roc_data.items(), colors_roc):
            auc = results[name]["ROC-AUC"]
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={auc})",
                line=dict(color=col, width=2),
            ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random (0.50)",
            line=dict(color=COLORS["t2"], width=1, dash="dash"),
        ))
        fig_roc.update_layout(
            **PLOTLY_LAYOUT,
            height=360,
            title=dict(text="ROC Curves — All Models", font=dict(size=12, color="#44445A"), x=0),
            xaxis=dict(**PLOTLY_LAYOUT["xaxis"], title="False Positive Rate"),
            yaxis=dict(**PLOTLY_LAYOUT["yaxis"], title="True Positive Rate"),
        )
        st.plotly_chart(fig_roc, use_container_width=True, config={"displayModeBar": False})

    with c2:
        # Confusion Matrix for best model
        cm = conf_mats["Gradient Boosting"]
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Retained", "Churned"], y=["Retained", "Churned"],
            color_continuous_scale=[[0, "#16161F"], [1, COLORS["accent"]]],
            text_auto=True,
        )
        fig_cm.update_layout(
            **PLOTLY_LAYOUT,
            height=360,
            title=dict(text="Confusion Matrix — Gradient Boosting", font=dict(size=12, color="#44445A"), x=0),
        )
        st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

    # Grouped bar comparison
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    fig_bar = go.Figure()
    bar_colors = [COLORS["accent"], COLORS["success"], COLORS["warn"], COLORS["purple"]]
    for (name, vals), col in zip(results.items(), bar_colors):
        fig_bar.add_trace(go.Bar(
            name=name,
            x=metrics_to_plot,
            y=[vals[m] for m in metrics_to_plot],
            marker_color=col,
            text=[f"{vals[m]:.3f}" for m in metrics_to_plot],
            textposition="outside",
            textfont=dict(size=9, color="#EEEEF5"),
        ))
    fig_bar.update_layout(
        **PLOTLY_LAYOUT,
        height=320,
        barmode="group",
        title=dict(text="All Metrics Comparison — Side by Side", font=dict(size=12, color="#44445A"), x=0),
        yaxis=dict(**PLOTLY_LAYOUT["yaxis"], range=[0, 1.05]),
    )
    st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

# ═══════════════════════════════════════════════════════════════
# PAGE: RISK CALCULATOR
# ═══════════════════════════════════════════════════════════════
elif pg == "Risk Calculator":
    st.markdown("## Customer Risk Calculator")
    st.caption("Input a customer profile to generate churn probability score with factor-level breakdown")
    st.markdown("---")

    c_form, c_result = st.columns([1, 1])

    with c_form:
        st.markdown("##### Customer Profile")
        with st.form("risk_form"):
            cc1, cc2 = st.columns(2)
            with cc1:
                credit  = st.number_input("Credit Score",       300, 850,  650, 10)
                age     = st.number_input("Age",                 18,  92,   38,   1)
                balance = st.number_input("Account Balance (€)", 0, 300000, 75000, 1000)
                products= st.selectbox("Num of Products",        [1, 2, 3, 4], index=1)
            with cc2:
                geo     = st.selectbox("Geography",      ["France", "Germany", "Spain"])
                gender  = st.selectbox("Gender",         ["Male", "Female"])
                tenure  = st.slider("Tenure (years)",     0, 10, 5)
                active  = st.selectbox("Member Status",  ["Active", "Inactive"])
                salary  = st.number_input("Est. Salary (€)", 0, 250000, 100000, 1000)
                has_card= st.selectbox("Has Credit Card", ["Yes", "No"])

            submitted = st.form_submit_button("⚡ Run Risk Analysis", use_container_width=True)

    with c_result:
        if submitted:
            # Build input
            row = {
                "CreditScore":      credit,
                "Age":              age,
                "Tenure":           tenure,
                "Balance":          balance,
                "NumOfProducts":    products,
                "HasCrCard":        1 if has_card == "Yes" else 0,
                "IsActiveMember":   1 if active == "Active" else 0,
                "EstimatedSalary":  salary,
                "Geography_France": 1 if geo == "France"  else 0,
                "Geography_Germany":1 if geo == "Germany" else 0,
                "Geography_Spain":  1 if geo == "Spain"   else 0,
                "Gender_Female":    1 if gender == "Female" else 0,
                "Gender_Male":      1 if gender == "Male"   else 0,
                "Balance_Salary_Ratio":   balance / (salary + 1),
                "Age_Tenure_Interaction": age * tenure,
                "Product_Activity":       products * (1 if active == "Active" else 0),
                "Balance_Zero":           1 if balance == 0 else 0,
            }
            inp = pd.DataFrame([row])[feat_cols]
            prob = gb_mdl.predict_proba(inp)[0][1]
            pct  = round(prob * 100, 1)

            if pct >= 65:
                tier_label = "● HIGH RISK"
                tier_class = "risk-high"
                tier_color = COLORS["danger"]
            elif pct >= 35:
                tier_label = "● MEDIUM RISK"
                tier_class = "risk-medium"
                tier_color = COLORS["warn"]
            else:
                tier_label = "● LOW RISK"
                tier_class = "risk-low"
                tier_color = COLORS["success"]

            st.markdown("##### Risk Score Output")

            # Gauge
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pct,
                number={"suffix": "%", "font": {"size": 42, "color": tier_color, "family": "Syne, sans-serif"}},
                gauge=dict(
                    axis=dict(range=[0, 100], tickcolor="#44445A", tickfont=dict(size=10, color="#44445A")),
                    bar=dict(color=tier_color, thickness=0.25),
                    bgcolor="rgba(0,0,0,0)",
                    borderwidth=0,
                    steps=[
                        dict(range=[0, 35],  color="rgba(16,201,131,0.12)"),
                        dict(range=[35, 65], color="rgba(245,166,35,0.12)"),
                        dict(range=[65, 100],color="rgba(245,65,107,0.12)"),
                    ],
                    threshold=dict(line=dict(color=tier_color, width=3), thickness=0.8, value=pct),
                ),
                title={"text": "Churn Probability", "font": {"size": 12, "color": "#44445A"}},
            ))
            fig_g.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=260,
                margin=dict(l=10, r=10, t=10, b=10),
                font=dict(family="JetBrains Mono", color="#8888A8"),
            )
            st.plotly_chart(fig_g, use_container_width=True, config={"displayModeBar": False})
            st.markdown(f'<div class="risk-badge {tier_class}">{tier_label}</div>', unsafe_allow_html=True)

            # Factor breakdown
            st.markdown("##### Risk Factor Breakdown")
            factors = []
            if age >= 43:
                factors.append({"Factor": f"Age {age} (elevated band)", "Direction": "↑ Risk", "Impact": "+High"})
            else:
                factors.append({"Factor": f"Age {age} (lower-risk band)", "Direction": "↓ Risk", "Impact": "-Low"})
            if products >= 3:
                factors.append({"Factor": f"{products} products (over-bundling)", "Direction": "↑ Risk", "Impact": "+Critical"})
            elif products == 2:
                factors.append({"Factor": "2 products (optimal)", "Direction": "↓ Risk", "Impact": "-High"})
            if geo == "Germany":
                factors.append({"Factor": "Germany market", "Direction": "↑ Risk", "Impact": "+High"})
            if active == "Inactive":
                factors.append({"Factor": "Inactive member", "Direction": "↑ Risk", "Impact": "+Medium"})
            else:
                factors.append({"Factor": "Active member", "Direction": "↓ Risk", "Impact": "-Medium"})
            if gender == "Female":
                factors.append({"Factor": "Female (52% higher rate)", "Direction": "↑ Risk", "Impact": "+Medium"})
            if balance > 80000:
                factors.append({"Factor": f"€{balance:,} balance (high-value)", "Direction": "↑ Risk", "Impact": "+Low"})

            fdf = pd.DataFrame(factors)
            st.dataframe(fdf, use_container_width=True, hide_index=True)

        else:
            st.markdown("""
            <div style="text-align:center;padding:60px 20px;color:#44445A">
              <div style="font-size:48px;margin-bottom:12px;opacity:0.3">⬡</div>
              <div style="font-size:14px">Complete the customer profile<br>and click <strong style="color:#8888A8">Run Risk Analysis</strong></div>
            </div>
            """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# PAGE: WHAT-IF SIMULATOR
# ═══════════════════════════════════════════════════════════════
elif pg == "What-If Simulator":
    st.markdown("## What-If Scenario Simulator")
    st.caption("Adjust parameters to model the real-time impact of retention interventions on churn probability")
    st.markdown("---")

    c_sliders, c_output = st.columns([1, 1])

    with c_sliders:
        st.markdown("##### Simulation Parameters")
        wi_age      = st.slider("Age",                  18, 80, 38)
        wi_products = st.slider("Number of Products",    1,  4,  2)
        wi_balance  = st.slider("Account Balance (€)", 0, 250000, 75000, 5000)
        wi_credit   = st.slider("Credit Score",         300, 850, 650)
        wi_tenure   = st.slider("Tenure (years)",        0, 10, 5)
        wi_salary   = st.slider("Estimated Salary (€)", 10000, 200000, 100000, 5000)

        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            wi_geo    = st.selectbox("Geography", ["France", "Germany", "Spain"], key="wi_geo")
        with cc2:
            wi_active = st.selectbox("Activity",  ["Active", "Inactive"],         key="wi_act")
        with cc3:
            wi_gender = st.selectbox("Gender",    ["Male", "Female"],              key="wi_gen")

    with c_output:
        # Build prediction
        wi_row = {
            "CreditScore":       wi_credit,
            "Age":               wi_age,
            "Tenure":            wi_tenure,
            "Balance":           wi_balance,
            "NumOfProducts":     wi_products,
            "HasCrCard":         1,
            "IsActiveMember":    1 if wi_active == "Active" else 0,
            "EstimatedSalary":   wi_salary,
            "Geography_France":  1 if wi_geo == "France"  else 0,
            "Geography_Germany": 1 if wi_geo == "Germany" else 0,
            "Geography_Spain":   1 if wi_geo == "Spain"   else 0,
            "Gender_Female":     1 if wi_gender == "Female" else 0,
            "Gender_Male":       1 if wi_gender == "Male"   else 0,
            "Balance_Salary_Ratio":    wi_balance / (wi_salary + 1),
            "Age_Tenure_Interaction":  wi_age * wi_tenure,
            "Product_Activity":        wi_products * (1 if wi_active == "Active" else 0),
            "Balance_Zero":            1 if wi_balance == 0 else 0,
        }
        wi_inp  = pd.DataFrame([wi_row])[feat_cols]
        wi_prob = gb_mdl.predict_proba(wi_inp)[0][1]
        wi_pct  = round(wi_prob * 100, 1)

        if wi_pct >= 65:
            wi_color = COLORS["danger"]
            wi_tier  = "● HIGH RISK — URGENT INTERVENTION"
            wi_guide = "Immediate personal outreach required. Offer dedicated relationship manager, fee waiver, or premium loyalty upgrade within **72 hours**."
        elif wi_pct >= 35:
            wi_color = COLORS["warn"]
            wi_tier  = "● MEDIUM RISK — PROACTIVE MONITORING"
            wi_guide = "Enroll in targeted digital retention campaign. Re-activate dormant features. Send personalized product recommendation within **2 weeks**."
        else:
            wi_color = COLORS["success"]
            wi_tier  = "● LOW RISK — STABLE"
            wi_guide = "Maintain standard engagement cadence. Flag for cross-sell opportunity. Review quarterly."

        st.markdown(f"""
        <div class="kpi-card" style="text-align:center">
          <div class="kpi-card-title">Live Churn Probability</div>
          <div style="font-size:72px;font-weight:800;color:{wi_color};line-height:1;font-family:Syne,sans-serif">{wi_pct}%</div>
          <div class="risk-badge {'risk-high' if wi_pct>=65 else 'risk-medium' if wi_pct>=35 else 'risk-low'}" style="margin-top:8px">{wi_tier}</div>
        </div>
        """, unsafe_allow_html=True)

        # Progress bar visualization
        fig_wi = go.Figure(go.Bar(
            x=[wi_pct], y=["Churn Risk"],
            orientation="h",
            marker=dict(
                color=wi_color,
                line=dict(width=0),
            ),
            text=[f"{wi_pct}%"],
            textposition="inside",
            textfont=dict(color="#fff", size=14, family="Syne"),
        ))
        fig_wi.add_trace(go.Bar(
            x=[100 - wi_pct], y=["Churn Risk"],
            orientation="h",
            marker=dict(color="rgba(255,255,255,0.05)", line=dict(width=0)),
            showlegend=False, hoverinfo="skip",
        ))
        fig_wi.update_layout(
            **PLOTLY_LAYOUT,
            height=90,
            barmode="stack",
            showlegend=False,
            margin=dict(l=0, r=0, t=10, b=10),
            xaxis=dict(range=[0, 100], visible=False),
            yaxis=dict(visible=False),
        )
        st.plotly_chart(fig_wi, use_container_width=True, config={"displayModeBar": False})

        st.markdown("##### Intervention Guidance")
        st.info(wi_guide)

        st.markdown("##### Sensitivity Analysis — Top Drivers")
        drivers = []
        if wi_age >= 43:
            drivers.append(("Age", wi_age, "High Impact — Middle-Age Risk Band"))
        if wi_products >= 3:
            drivers.append(("Products", wi_products, "Critical — Over-Bundling Detected"))
        elif wi_products == 1:
            drivers.append(("Products", wi_products, "Moderate — Under-Engaged"))
        if wi_geo == "Germany":
            drivers.append(("Geography", "Germany", "High — 2× Market Churn Rate"))
        if wi_active == "Inactive":
            drivers.append(("Activity", "Inactive", "Medium — Engagement Deficit"))

        for d in drivers[:4]:
            st.markdown(f"- **{d[0]}:** `{d[1]}` — {d[2]}")
