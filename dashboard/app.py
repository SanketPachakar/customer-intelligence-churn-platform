"""
Customer Intelligence Platform — Dashboard
Run: streamlit run dashboard/app.py
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.explainability.explain import load_artifacts, explain_customer, compute_feature_medians

st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# THEME
# ----------------------------------------------------------------------------
PRIMARY = "#6C5CE7"
DANGER = "#E74C3C"
WARNING = "#F39C12"
SUCCESS = "#2ECC71"
MUTED = "#8A8FA3"
BG_CARD = "#161B29"
TEXT = "#EAEAF2"

st.markdown(f"""
<style>
    .stApp {{ background-color: #0E1117; }}
    #MainMenu, footer, header {{visibility: hidden;}}

    .hero {{
        background: linear-gradient(135deg, #6C5CE7 0%, #341f97 100%);
        padding: 28px 32px;
        border-radius: 16px;
        margin-bottom: 24px;
    }}
    .hero h1 {{ color: white; margin: 0; font-size: 28px; font-weight: 700; }}
    .hero p {{ color: rgba(255,255,255,0.85); margin: 6px 0 0 0; font-size: 14px; }}

    .kpi-card {{
        background: {BG_CARD};
        border: 1px solid #2A2F45;
        border-radius: 14px;
        padding: 20px 22px;
        text-align: left;
    }}
    .kpi-label {{
        color: {MUTED};
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 6px;
        font-weight: 600;
    }}
    .kpi-value {{ color: {TEXT}; font-size: 30px; font-weight: 700; line-height: 1.1; }}
    .kpi-sub {{ font-size: 12px; margin-top: 6px; font-weight: 600; }}

    .section-title {{
        color: {TEXT};
        font-size: 18px;
        font-weight: 700;
        margin: 8px 0 14px 0;
        padding-left: 10px;
        border-left: 4px solid {PRIMARY};
    }}

    .chart-card {{
        background: {BG_CARD};
        border: 1px solid #2A2F45;
        border-radius: 14px;
        padding: 18px 20px 6px 20px;
        margin-bottom: 20px;
    }}

    .badge {{
        display: inline-block;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }}
    .badge-high {{ background: rgba(231,76,60,0.15); color: {DANGER}; }}
    .badge-med  {{ background: rgba(243,156,18,0.15); color: {WARNING}; }}
    .badge-low  {{ background: rgba(46,204,113,0.15); color: {SUCCESS}; }}

    .reason-pill {{
        background: #1E2438;
        border-left: 3px solid {DANGER};
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        color: {TEXT};
        font-size: 14px;
    }}
    .reason-pill.positive {{ border-left-color: {SUCCESS}; }}

    .action-box {{
        background: linear-gradient(135deg, rgba(108,92,231,0.18), rgba(52,31,151,0.18));
        border: 1px solid rgba(108,92,231,0.4);
        border-radius: 12px;
        padding: 16px 20px;
        color: {TEXT};
        font-size: 15px;
        font-weight: 600;
    }}

    div[data-testid="stNumberInput"] input {{
        background-color: {BG_CARD} !important;
        color: {TEXT} !important;
        border-radius: 8px !important;
    }}
    .stButton > button {{
        background: {PRIMARY};
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 8px 22px;
    }}
    .stButton > button:hover {{ background: #5849c4; }}
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=TEXT, size=12),
    margin=dict(l=10, r=10, t=30, b=10),
    height=300,
)
SEGMENT_COLORS = {
    "High Value / At Risk": DANGER,
    "High Value / Loyal/Active": SUCCESS,
    "Low Value / At Risk": WARNING,
    "Low Value / Loyal/Active": MUTED,
}

# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("data/processed/customer_intelligence_final.csv")

@st.cache_resource
def load_model_artifacts():
    return load_artifacts("data/processed/churn_model.pkl")

try:
    df = load_data()
    artifacts = load_model_artifacts()
    medians = compute_feature_medians(df, artifacts)
except FileNotFoundError:
    st.error("No processed data found. Run `python run_pipeline.py` first, then reload this page.")
    st.stop()

# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>📊 Customer Intelligence Platform</h1>
    <p>Churn prediction · Customer lifetime value · Revenue at risk · Retention recommendations</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# KPI ROW
# ----------------------------------------------------------------------------
total = len(df)
high_risk = int((df["churn_probability"] >= 0.5).sum())
rev_at_risk = df["revenue_at_risk"].sum()
avg_risk = df["churn_probability"].mean()

k1, k2, k3, k4 = st.columns(4)
kpis = [
    (k1, "Total Customers", f"{total:,}", None, None),
    (k2, "High Risk Customers", f"{high_risk:,}", f"{high_risk/total:.1%} of base", DANGER),
    (k3, "Revenue At Risk", f"₹{rev_at_risk/1e7:.2f} Cr", f"₹{rev_at_risk:,.0f} total", WARNING),
    (k4, "Average Churn Risk", f"{avg_risk:.1%}", None, None),
]
for col, label, value, sub, color in kpis:
    sub_html = f'<div class="kpi-sub" style="color:{color}">{sub}</div>' if sub else ""
    col.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# CHARTS
# ----------------------------------------------------------------------------
st.markdown('<div class="section-title">Portfolio Overview</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)

with c1:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**Churn Probability Distribution**")
    fig = px.histogram(df, x="churn_probability", nbins=20, color_discrete_sequence=[PRIMARY])
    fig.update_layout(**PLOTLY_LAYOUT, xaxis_title="Churn probability", yaxis_title="Customers",
                       bargap=0.05)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

with c2:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**Customers by Segment**")
    seg_counts = df["segment"].value_counts().reset_index()
    seg_counts.columns = ["segment", "count"]
    fig = px.pie(seg_counts, names="segment", values="count", hole=0.55,
                 color="segment", color_discrete_map=SEGMENT_COLORS)
    fig.update_traces(textinfo="percent+label", textfont_size=11)
    fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

c3, c4 = st.columns(2)
with c3:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**Revenue at Risk by Segment**")
    rev_seg = df.groupby("segment")["revenue_at_risk"].sum().reset_index().sort_values("revenue_at_risk")
    fig = px.bar(rev_seg, x="revenue_at_risk", y="segment", orientation="h",
                 color="segment", color_discrete_map=SEGMENT_COLORS)
    fig.update_layout(**PLOTLY_LAYOUT, showlegend=False, xaxis_title="Revenue at risk (₹)", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

with c4:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown("**Churn Rate by Subscription Plan**")
    plan_risk = df.groupby("plan")["churn_probability"].mean().reset_index().sort_values("churn_probability")
    fig = px.bar(plan_risk, x="plan", y="churn_probability", color_discrete_sequence=[PRIMARY])
    fig.update_layout(**PLOTLY_LAYOUT, yaxis_title="Avg churn probability", xaxis_title="",
                       yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown('</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# CUSTOMER LOOKUP
# ----------------------------------------------------------------------------
st.markdown('<div class="section-title">🔍 Customer Lookup</div>', unsafe_allow_html=True)

lc1, lc2 = st.columns([3, 1])
with lc1:
    customer_id = st.number_input(
        "Customer ID", min_value=int(df["customer_id"].min()), max_value=int(df["customer_id"].max()),
        value=int(df["customer_id"].iloc[0]), label_visibility="collapsed",
    )
with lc2:
    search = st.button("Look up →", use_container_width=True)

if search or "last_customer" in st.session_state:
    if search:
        st.session_state["last_customer"] = customer_id
    cid = st.session_state.get("last_customer", customer_id)
    row = df[df["customer_id"] == cid]

    if row.empty:
        st.error("Customer not found.")
    else:
        r = row.iloc[0]
        risk = r["churn_probability"]
        risk_class = "badge-high" if risk >= 0.5 else ("badge-med" if risk >= 0.25 else "badge-low")
        risk_label = "High Risk" if risk >= 0.5 else ("Medium Risk" if risk >= 0.25 else "Low Risk")

        st.markdown("<br>", unsafe_allow_html=True)
        p1, p2, p3, p4 = st.columns(4)
        p1.markdown(f"""<div class="kpi-card"><div class="kpi-label">Customer Lifetime Value</div>
            <div class="kpi-value">₹{r['clv']:,.0f}</div></div>""", unsafe_allow_html=True)
        p2.markdown(f"""<div class="kpi-card"><div class="kpi-label">Churn Probability</div>
            <div class="kpi-value">{risk:.0%}</div>
            <div class="kpi-sub"><span class="badge {risk_class}">{risk_label}</span></div></div>""",
            unsafe_allow_html=True)
        p3.markdown(f"""<div class="kpi-card"><div class="kpi-label">Segment</div>
            <div class="kpi-value" style="font-size:18px;">{r['segment']}</div></div>""",
            unsafe_allow_html=True)
        p4.markdown(f"""<div class="kpi-card"><div class="kpi-label">Revenue at Risk</div>
            <div class="kpi-value">₹{r['revenue_at_risk']:,.0f}</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        r1, r2 = st.columns([1, 1])

        with r1:
            st.markdown("**Why this prediction?**")
            explanation = explain_customer(int(cid), df, artifacts, medians=medians)
            if explanation and explanation["top_reasons"]:
                for reason in explanation["top_reasons"]:
                    cls = "" if reason["direction"] == "+" else "positive"
                    arrow = "🔺 raises" if reason["direction"] == "+" else "🔻 lowers"
                    st.markdown(
                        f'<div class="reason-pill {cls}">{reason["feature"].capitalize()} '
                        f'— {arrow} churn risk</div>', unsafe_allow_html=True
                    )
            else:
                st.markdown('<div class="reason-pill positive">No standout risk factors — '
                             'profile is close to typical.</div>', unsafe_allow_html=True)

        with r2:
            st.markdown("**Recommended Action**")
            st.markdown(f'<div class="action-box">🎯 {r["recommended_action"]}</div>',
                        unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Profile Snapshot**")
            snap = pd.DataFrame({
                "Metric": ["Age", "City", "Plan", "Tenure (days)", "Total spend", "Support tickets",
                           "Avg review rating"],
                "Value": [int(r["age"]), r["city"], r["plan"], int(r["tenure_days"]),
                          f"₹{r['monetary']:,.0f}", int(r["total_tickets"]), f"{r['avg_review_rating']:.1f} / 5"],
            })
            st.dataframe(snap, hide_index=True, use_container_width=True)
