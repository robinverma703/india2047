"""
app.py
------
India@2047 — ML-Based Development Trajectory Simulator
Streamlit dashboard entry point.

Run:
    streamlit run app.py

If the model hasn't been trained yet, this app will automatically train it
on first launch (calls src.train_model.main()) so the "run experience" stays
frictionless — but you can also run `python src/train_model.py` manually.
"""

import os
import sys
import math

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.utils import INDICATORS, FEATURE_ORDER, SCENARIOS, TIMELINE_YEARS
from src.prediction import (
    load_model,
    load_metrics,
    load_feature_importance,
    load_historical_trajectory,
    predict_score,
    simulate_trajectory,
    simulate_all_scenarios,
    summarize_simulation,
    ModelNotTrainedError,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="India@2047 | ML Development Trajectory Simulator",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Auto-train on first run if artifacts are missing
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join("models", "model.pkl")
if not os.path.exists(MODEL_PATH):
    with st.spinner("First-time setup: generating dataset & training model..."):
        from src.train_model import main as train_main
        train_main()

# ---------------------------------------------------------------------------
# Independence Day signature element: a slow-spinning 24-spoke Ashoka Chakra,
# rendered as an SVG watermark behind the hero title. The 24 spokes are drawn
# programmatically (one per 15°) rather than hard-coded.
# ---------------------------------------------------------------------------
_chakra_spokes = "".join(
    f'<line x1="150" y1="150" x2="{150 + 128*math.cos(math.radians(i*15)):.1f}" '
    f'y2="{150 + 128*math.sin(math.radians(i*15)):.1f}" stroke="#3D5AFE" stroke-width="2"/>'
    for i in range(24)
)
CHAKRA_SVG = f"""<svg class="chakra-watermark" viewBox="0 0 300 300" xmlns="http://www.w3.org/2000/svg">
    <circle cx="150" cy="150" r="140" fill="none" stroke="#3D5AFE" stroke-width="2.5"/>
    <circle cx="150" cy="150" r="128" fill="none" stroke="#3D5AFE" stroke-width="1"/>
    {_chakra_spokes}
    <circle cx="150" cy="150" r="16" fill="#3D5AFE"/>
</svg>"""

# Floating tricolor embers (rising particles) for the hero backdrop.
_ember_colors = ["#FF9933", "#FFFFFF", "#138808"]
EMBERS_HTML = "".join(
    f'<span class="ember" style="left:{6 + i*7.5:.1f}%; '
    f'background:{_ember_colors[i % 3]}; '
    f'animation-duration:{9 + (i % 5)*1.6:.1f}s; '
    f'animation-delay:-{(i * 1.3) % 9:.1f}s;"></span>'
    for i in range(13)
)

# ---------------------------------------------------------------------------
# Premium CSS — animated gradients, glassmorphism, smooth motion
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background: radial-gradient(circle at 20% 20%, #0f1c3f 0%, #0a0e27 45%, #05060f 100%);
        background-attachment: fixed;
    }

    /* ---------------- Independence Day tricolor ribbon (top of page) ---------------- */
    .flag-ribbon {
        position: fixed;
        top: 0; left: 0; right: 0;
        height: 5px;
        background: linear-gradient(90deg,
            #FF9933 0%, #FF9933 33%,
            #FFFFFF 33%, #FFFFFF 66%,
            #138808 66%, #138808 100%);
        background-size: 220% 100%;
        z-index: 999999;
        animation: ribbonWave 10s ease-in-out infinite;
    }
    @keyframes ribbonWave {
        0%, 100% { background-position: 0% 0; }
        50% { background-position: 100% 0; }
    }

    /* ---------------- Ashoka Chakra watermark (signature element) ---------------- */
    .chakra-wrap {
        position: absolute;
        top: 50%; left: 50%;
        width: 480px;
        height: 480px;
        transform: translate(-50%, -50%);
        z-index: 0;
        pointer-events: none;
    }
    .chakra-watermark {
        width: 100%;
        height: 100%;
        opacity: 0.09;
        animation: chakraSpin 100s linear infinite;
    }
    @keyframes chakraSpin {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }

    /* ---------------- Floating tricolor embers ---------------- */
    .ember {
        position: absolute;
        bottom: -10px;
        width: 5px; height: 5px;
        border-radius: 50%;
        opacity: 0;
        filter: blur(0.4px);
        box-shadow: 0 0 6px currentColor;
        animation-name: emberRise;
        animation-timing-function: ease-in;
        animation-iteration-count: infinite;
        pointer-events: none;
        z-index: 0;
    }
    @keyframes emberRise {
        0%   { transform: translateY(0) scale(0.6); opacity: 0; }
        12%  { opacity: 0.75; }
        88%  { opacity: 0.35; }
        100% { transform: translateY(-320px) scale(1); opacity: 0; }
    }

    /* ---------------- Custom tricolor scrollbar ---------------- */
    ::-webkit-scrollbar { width: 10px; }
    ::-webkit-scrollbar-track { background: #05060f; }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #FF9933, #e9e9e9 50%, #138808);
        border-radius: 10px;
    }

    /* Animated gradient orb backdrop */
    .stApp::before {
        content: "";
        position: fixed;
        top: -20%;
        left: -10%;
        width: 60%;
        height: 60%;
        background: radial-gradient(circle, rgba(255,153,51,0.18) 0%, rgba(255,153,51,0) 70%);
        filter: blur(60px);
        animation: floatOrb1 18s ease-in-out infinite;
        pointer-events: none;
        z-index: 0;
    }
    .stApp::after {
        content: "";
        position: fixed;
        bottom: -20%;
        right: -10%;
        width: 55%;
        height: 55%;
        background: radial-gradient(circle, rgba(19,136,8,0.20) 0%, rgba(19,136,8,0) 70%);
        filter: blur(60px);
        animation: floatOrb2 22s ease-in-out infinite;
        pointer-events: none;
        z-index: 0;
    }
    @keyframes floatOrb1 {
        0%, 100% { transform: translate(0,0) scale(1); }
        50% { transform: translate(40px, 60px) scale(1.15); }
    }
    @keyframes floatOrb2 {
        0%, 100% { transform: translate(0,0) scale(1); }
        50% { transform: translate(-30px, -50px) scale(1.1); }
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
        position: relative;
        z-index: 1;
    }

    /* ---------------- Hero ---------------- */
    .hero-wrap {
        position: relative;
        overflow: hidden;
        text-align: center;
        padding: 2.5rem 1rem 2rem 1rem;
        animation: fadeInUp 0.9s ease;
    }
    .hero-badge {
        position: relative;
        z-index: 2;
        display: inline-block;
        padding: 6px 18px;
        border-radius: 999px;
        background: linear-gradient(90deg, rgba(255,153,51,0.15), rgba(19,136,8,0.15));
        border: 1px solid rgba(255,255,255,0.15);
        color: #f5f5f5;
        font-size: 0.8rem;
        letter-spacing: 0.08em;
        margin-bottom: 1.2rem;
        font-weight: 500;
    }
    .live-dot {
        display: inline-block;
        width: 8px; height: 8px;
        border-radius: 50%;
        background: #FF6D00;
        margin-right: 8px;
        vertical-align: middle;
        animation: pulseDot 1.8s infinite;
    }
    @keyframes pulseDot {
        0%   { box-shadow: 0 0 0 0 rgba(255,109,0,0.6); }
        70%  { box-shadow: 0 0 0 9px rgba(255,109,0,0); }
        100% { box-shadow: 0 0 0 0 rgba(255,109,0,0); }
    }
    .hero-title {
        position: relative;
        z-index: 2;
        font-family: 'Poppins', sans-serif;
        font-weight: 800;
        font-size: 3.4rem;
        line-height: 1.1;
        margin: 0;
        background: linear-gradient(90deg, #FF9933 0%, #FFFFFF 45%, #138808 100%);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        animation: shimmer 6s linear infinite;
    }
    @keyframes shimmer {
        0% { background-position: 0% center; }
        100% { background-position: 200% center; }
    }
    .hero-subtitle {
        position: relative;
        z-index: 2;
        font-size: 1.15rem;
        color: #b8c0d4;
        max-width: 720px;
        margin: 1rem auto 0.4rem auto;
        font-weight: 400;
        line-height: 1.55;
    }
    .hero-tag {
        position: relative;
        z-index: 2;
        font-size: 0.95rem;
        color: #7d8aa8;
        margin-top: 0.6rem;
        letter-spacing: 0.03em;
    }
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(18px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* ---------------- Glass card ---------------- */
    .glass-card {
        position: relative;
        overflow: hidden;
        background: rgba(255,255,255,0.045);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 20px;
        padding: 1.6rem 1.6rem;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        transition: transform 0.25s ease, box-shadow 0.25s ease, border 0.25s ease;
        box-shadow: 0 8px 32px rgba(0,0,0,0.25);
        margin-bottom: 1rem;
    }
    .glass-card::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #FF9933, #FFFFFF 50%, #138808);
        opacity: 0.55;
    }
    .glass-card:hover {
        transform: translateY(-4px);
        border: 1px solid rgba(255,153,51,0.35);
        box-shadow: 0 14px 40px rgba(255,153,51,0.12);
    }

    .section-title {
        font-family: 'Poppins', sans-serif;
        font-weight: 700;
        font-size: 1.5rem;
        color: #f5f5f5;
        margin-top: 2.4rem;
        margin-bottom: 0.4rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .section-subtitle {
        color: #8a93ac;
        font-size: 0.95rem;
        margin-bottom: 1.3rem;
    }

    /* ---------------- Metric cards ---------------- */
    .metric-label {
        font-size: 0.82rem;
        color: #9aa4bd;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.35rem;
    }
    .metric-value {
        font-family: 'Poppins', sans-serif;
        font-size: 2.1rem;
        font-weight: 700;
        color: #ffffff;
    }
    .metric-delta-positive { color: #4ade80; font-size: 0.95rem; font-weight: 600;}
    .metric-delta-neutral { color: #9aa4bd; font-size: 0.95rem; font-weight: 600;}

    /* ---------------- Scenario pill buttons via radio ---------------- */
    div[role="radiogroup"] {
        gap: 0.6rem;
    }

    /* ---------------- Simulate Button ---------------- */
    .stButton > button {
        background: linear-gradient(90deg, #FF9933, #FF6D00 50%, #138808);
        background-size: 200% auto;
        color: white;
        border: none;
        border-radius: 14px;
        padding: 0.85rem 2.2rem;
        font-weight: 700;
        font-size: 1.05rem;
        letter-spacing: 0.02em;
        transition: all 0.3s ease;
        box-shadow: 0 6px 20px rgba(255,109,0,0.35);
        width: 100%;
    }
    .stButton > button:hover {
        background-position: right center;
        transform: translateY(-2px) scale(1.01);
        box-shadow: 0 10px 28px rgba(255,109,0,0.5);
    }

    /* ---------------- Timeline ---------------- */
    .timeline-wrap {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 2rem 0 1rem 0;
        position: relative;
    }
    .timeline-item {
        text-align: center;
        flex: 1;
        position: relative;
        z-index: 1;
    }
    .timeline-year {
        font-family: 'Poppins', sans-serif;
        font-weight: 800;
        font-size: 1.6rem;
        background: linear-gradient(90deg, #FF9933, #ffffff, #138808);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .timeline-label {
        color: #9aa4bd;
        font-size: 0.85rem;
        margin-top: 0.2rem;
    }
    .timeline-line {
        position: absolute;
        top: 18px;
        left: 8%;
        right: 8%;
        height: 2px;
        background: linear-gradient(90deg, rgba(255,153,51,0.5), rgba(255,255,255,0.3), rgba(19,136,8,0.5));
        z-index: 0;
    }

    /* Disclaimer */
    .disclaimer-box {
        background: rgba(255,255,255,0.03);
        border: 1px dashed rgba(255,255,255,0.18);
        border-radius: 14px;
        padding: 1rem 1.3rem;
        color: #8a93ac;
        font-size: 0.85rem;
        margin-top: 2.5rem;
        line-height: 1.6;
    }

    /* Sliders */
    .stSlider label {
        color: #dfe4ef !important;
        font-weight: 500;
    }

    hr {
        border-color: rgba(255,255,255,0.08);
    }

    .footer-credit {
        text-align: center;
        color: #5c6482;
        font-size: 0.8rem;
        margin-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Load model + metadata (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    return load_model()

@st.cache_data
def get_metrics():
    return load_metrics()

@st.cache_data
def get_importance():
    return load_feature_importance()

@st.cache_data
def get_historical():
    return load_historical_trajectory()

try:
    model = get_model()
    metrics = get_metrics()
    importance = get_importance()
    historical_df = get_historical()
except ModelNotTrainedError as e:
    st.error(str(e))
    st.stop()

# ---------------------------------------------------------------------------
# Hero section
# ---------------------------------------------------------------------------
st.markdown('<div class="flag-ribbon"></div>', unsafe_allow_html=True)

st.markdown(
    f"""
    <div class="hero-wrap">
        <div class="chakra-wrap">{CHAKRA_SVG}</div>
        {EMBERS_HTML}
        <div class="hero-badge"><span class="live-dot"></span>15 AUGUST 2026 &nbsp;•&nbsp; INDEPENDENCE DAY SPECIAL &nbsp;•&nbsp; 1947 → 2026 → 2047</div>
        <div class="hero-title">India@2047</div>
        <div class="hero-subtitle">
            Exploring India's Development Trajectory with Machine Learning —
            an experimental ML-powered simulation exploring how development
            indicators could influence India's long-term trajectory.
        </div>
        <div class="hero-tag">Scenario simulation based on selected indicators — not an official forecast.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Real historical data section
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">📚 India\'s Real Development Trend (2015–2026)</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Grounded in real, sourced data — World Bank, WHO, PLFS (MoSPI) &amp; DPIIT (Startup India). See the README for exact figures &amp; citations.</div>',
    unsafe_allow_html=True,
)

fig_hist = go.Figure()
fig_hist.add_trace(
    go.Scatter(
        x=historical_df["year"],
        y=historical_df["development_score"],
        mode="lines+markers",
        line=dict(width=4, color="#FFFFFF", shape="spline"),
        marker=dict(size=8, color="#FF9933", line=dict(width=2, color="#138808")),
        fill="tozeroy",
        fillcolor="rgba(255,153,51,0.08)",
        name="Real Development Score",
    )
)
fig_hist.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#dfe4ef"),
    margin=dict(l=10, r=10, t=20, b=10),
    xaxis=dict(title="Year", gridcolor="rgba(255,255,255,0.06)", dtick=1),
    yaxis=dict(title="Development Score (real, computed)", range=[0, 100], gridcolor="rgba(255,255,255,0.06)"),
    height=320,
    showlegend=False,
)
st.plotly_chart(fig_hist, use_container_width=True)
st.caption("This score is computed from real sourced indicator values using a transparent, documented weighted formula — it is not an official government index.")

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "indicator_values" not in st.session_state:
    st.session_state.indicator_values = {k: v["default"] for k, v in INDICATORS.items()}
if "scenario" not in st.session_state:
    st.session_state.scenario = "Balanced"
if "simulated" not in st.session_state:
    st.session_state.simulated = False

# ---------------------------------------------------------------------------
# Controls: sliders + scenario + simulate button
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">🎛️ Simulator Controls</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Adjust each indicator to reflect an assumption about India\'s current or target standing, then simulate.</div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="glass-card">', unsafe_allow_html=True)

col1, col2 = st.columns(2)
indicator_keys = list(INDICATORS.keys())
half = len(indicator_keys) // 2 + len(indicator_keys) % 2

with col1:
    for key in indicator_keys[:half]:
        meta = INDICATORS[key]
        st.session_state.indicator_values[key] = st.slider(
            f"{meta['label']}",
            min_value=0,
            max_value=100,
            value=int(st.session_state.indicator_values[key]),
            help=meta["description"],
            key=f"slider_{key}",
        )

with col2:
    for key in indicator_keys[half:]:
        meta = INDICATORS[key]
        st.session_state.indicator_values[key] = st.slider(
            f"{meta['label']}",
            min_value=0,
            max_value=100,
            value=int(st.session_state.indicator_values[key]),
            help=meta["description"],
            key=f"slider_{key}",
        )

st.markdown("<br>", unsafe_allow_html=True)

scenario_choice = st.radio(
    "Select a scenario",
    options=list(SCENARIOS.keys()),
    index=list(SCENARIOS.keys()).index(st.session_state.scenario),
    horizontal=True,
    help="Controls how fast indicators are assumed to improve toward 2047.",
)
st.session_state.scenario = scenario_choice
st.caption(f"💡 {SCENARIOS[scenario_choice]['description']}")

st.markdown("<br>", unsafe_allow_html=True)
simulate_clicked = st.button("🇮🇳  Simulate India@2047")
if simulate_clicked:
    st.session_state.simulated = True

st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Results (shown once user has simulated at least once)
# ---------------------------------------------------------------------------
if st.session_state.simulated:
    indicator_values = st.session_state.indicator_values
    scenario_name = st.session_state.scenario

    summary = summarize_simulation(model, indicator_values, scenario_name)
    trajectory_df = summary["trajectory"]

    st.markdown('<div class="section-title">📈 Simulation Results</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Based on your selected indicators and scenario.</div>', unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    delta_class = "metric-delta-positive" if summary["improvement_pct"] >= 0 else "metric-delta-neutral"
    with m1:
        st.markdown(
            f"""<div class="glass-card">
                <div class="metric-label">Current Development Score</div>
                <div class="metric-value">{summary['current_score']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""<div class="glass-card">
                <div class="metric-label">Projected 2047 Score</div>
                <div class="metric-value">{summary['projected_2047']}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""<div class="glass-card">
                <div class="metric-label">Growth Potential</div>
                <div class="metric-value"><span class="{delta_class}">{'+' if summary['improvement_pct'] >= 0 else ''}{summary['improvement_pct']}%</span></div>
            </div>""",
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f"""<div class="glass-card">
                <div class="metric-label">Scenario</div>
                <div class="metric-value" style="font-size:1.5rem;">{scenario_name}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    # ---------------- Trajectory chart (all scenarios) ----------------
    st.markdown('<div class="section-title">📊 Development Trajectory (2026 → 2047)</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Compare how each scenario evolves given your selected indicator inputs.</div>', unsafe_allow_html=True)

    all_scenarios = simulate_all_scenarios(model, indicator_values)

    fig = go.Figure()
    for name, df in all_scenarios.items():
        is_selected = name == scenario_name
        fig.add_trace(
            go.Scatter(
                x=df["year"],
                y=df["score"],
                mode="lines+markers",
                name=name,
                line=dict(
                    width=4 if is_selected else 2,
                    color=SCENARIOS[name]["color"],
                    dash="solid" if is_selected else "dot",
                ),
                marker=dict(size=9 if is_selected else 5),
                opacity=1.0 if is_selected else 0.55,
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#dfe4ef"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(title="Year", gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(title="Development Score", range=[0, 100], gridcolor="rgba(255,255,255,0.06)"),
        height=440,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ---------------- Indicator analysis ----------------
    st.markdown('<div class="section-title">🧭 Indicator Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">How much each indicator contributes to the model\'s predictions overall.</div>', unsafe_allow_html=True)

    imp_labels = [INDICATORS[k]["label"] for k in importance.keys()]
    imp_values = list(importance.values())

    fig_imp = go.Figure(
        go.Bar(
            x=imp_values,
            y=imp_labels,
            orientation="h",
            marker=dict(
                color=imp_values,
                colorscale=[[0, "#138808"], [0.5, "#FFFFFF"], [1, "#FF9933"]],
            ),
            text=[f"{v*100:.1f}%" for v in imp_values],
            textposition="outside",
        )
    )
    fig_imp.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#dfe4ef"),
        margin=dict(l=10, r=40, t=20, b=10),
        xaxis=dict(title="Relative Importance", gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(autorange="reversed"),
        height=380,
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    # ---------------- Explainable ML ----------------
    st.markdown('<div class="section-title">🧠 What Influenced This Prediction?</div>', unsafe_allow_html=True)
    top_features = list(importance.items())[:3]
    top_text = ", ".join([f"**{INDICATORS[k]['label']}** ({v*100:.1f}%)" for k, v in top_features])
    st.markdown(
        f"""<div class="glass-card">
        The model (a Random Forest Regressor) learns non-linear relationships between indicators
        and the overall development score. Across its training data, the indicators with the
        highest overall influence on predictions are: {top_text}.
        This reflects the model's learned feature importances — not a claim about real-world
        policy priorities.
        </div>""",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Model performance section (always visible)
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">📐 Model Performance</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">Evaluated on a held-out 20% test split of a real-data-anchored training set (interpolated between India\'s real 2015–2026 indicator values).</div>', unsafe_allow_html=True)

p1, p2, p3, p4 = st.columns(4)
with p1:
    st.markdown(f"""<div class="glass-card"><div class="metric-label">MAE</div><div class="metric-value" style="font-size:1.7rem;">{metrics['mae']}</div></div>""", unsafe_allow_html=True)
with p2:
    st.markdown(f"""<div class="glass-card"><div class="metric-label">RMSE</div><div class="metric-value" style="font-size:1.7rem;">{metrics['rmse']}</div></div>""", unsafe_allow_html=True)
with p3:
    st.markdown(f"""<div class="glass-card"><div class="metric-label">R² Score</div><div class="metric-value" style="font-size:1.7rem;">{metrics['r2']}</div></div>""", unsafe_allow_html=True)
with p4:
    st.markdown(f"""<div class="glass-card"><div class="metric-label">Model</div><div class="metric-value" style="font-size:1.2rem;">Random Forest</div></div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# India at 100 timeline
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">🇮🇳 India at 100</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="glass-card">
        <div class="timeline-wrap">
            <div class="timeline-line"></div>
            <div class="timeline-item">
                <div class="timeline-year">1947</div>
                <div class="timeline-label">Independence</div>
            </div>
            <div class="timeline-item">
                <div class="timeline-year">2026</div>
                <div class="timeline-label">80 Years of Independence</div>
            </div>
            <div class="timeline-item">
                <div class="timeline-year">2047</div>
                <div class="timeline-label">100 Years of Independence</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Disclaimer
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="disclaimer-box">
        ⚠️ <strong>Disclaimer:</strong> This project is an experimental machine-learning
        simulation and does not represent an official forecast, government projection,
        or economic prediction for India. The underlying model is trained on India's real,
        sourced historical indicator values (2015–2026) augmented via interpolation for
        ML robustness — see README.md for full methodology, sources and limitations.
    </div>
    <div class="footer-credit">Built with Streamlit, Scikit-learn &amp; Plotly · India@2047 Simulator</div>
    """,
    unsafe_allow_html=True,
)
