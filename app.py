import streamlit as st
import os

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="XSMELL Framework",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

[data-testid="stAppViewContainer"] {
    background: #F4F7FC;
}

[data-testid="stSidebar"] {
    background: #0F172A;
}

[data-testid="stSidebar"] * {
    color: white;
}

.main-title {
    font-size: 54px;
    font-weight: 800;
    color: #111827;
    margin-bottom: 10px;
}

.sub-title {
    font-size: 20px;
    color: #4B5563;
    margin-bottom: 35px;
}

.metric-card {
    background: white;
    padding: 28px;
    border-radius: 20px;
    box-shadow: 0px 4px 18px rgba(0,0,0,0.08);
    text-align: center;
    border: 1px solid #E5E7EB;
    transition: 0.3s;
}

.metric-card:hover {
    transform: translateY(-4px);
}

.metric-number {
    font-size: 42px;
    font-weight: bold;
    color: #2563EB;
}

.metric-label {
    font-size: 18px;
    color: #6B7280;
}

.feature-card {
    background: white;
    padding: 35px;
    border-radius: 22px;
    box-shadow: 0px 5px 20px rgba(0,0,0,0.08);
    border: 1px solid #E5E7EB;
    height: 240px;
    transition: 0.3s;
}

.feature-card:hover {
    transform: scale(1.02);
}

.feature-title {
    font-size: 32px;
    font-weight: 700;
    color: #111827;
    margin-bottom: 15px;
}

.feature-text {
    font-size: 18px;
    color: #4B5563;
    line-height: 1.7;
}

.section-title {
    font-size: 36px;
    font-weight: 700;
    color: #111827;
    margin-top: 20px;
    margin-bottom: 25px;
}

.footer {
    text-align: center;
    color: #6B7280;
    font-size: 16px;
    margin-top: 50px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="main-title">
🧠 XSMELL Framework
</div>

<div class="sub-title">
AI-Powered Code Smell Detection, Explainable AI Analysis,
and Intelligent Refactoring Recommendation System
</div>
""", unsafe_allow_html=True)

# =========================================================
# METRICS
# =========================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-number">120K+</div>
        <div class="metric-label">Dataset Records</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-number">15</div>
        <div class="metric-label">Code Smell Types</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-number">92.3%</div>
        <div class="metric-label">F1-Score</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-number">XGBoost</div>
        <div class="metric-label">AI Model</div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# FEATURES SECTION
# =========================================================

st.markdown("""
<div class="section-title">
✨ Main Features
</div>
""", unsafe_allow_html=True)

col5, col6 = st.columns(2)

with col5:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-title">📊 Smart Dashboard</div>
        <div class="feature-text">
        Interactive analytics dashboard for monitoring prediction results,
        dataset distributions, and AI insights in real time.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-title">🔎 Prediction Engine</div>
        <div class="feature-text">
        Predict code smell type, severity level, and generate intelligent
        refactoring recommendations using machine learning.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

col7, col8 = st.columns(2)

with col7:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-title">🧠 Explainable AI</div>
        <div class="feature-text">
        SHAP-powered explainability module for understanding feature importance,
        model reasoning, and prediction transparency.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col8:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-title">📄 Automated Reporting</div>
        <div class="feature-text">
        Generate AI-assisted reports and export prediction summaries
        automatically for software engineering analysis.
        </div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# SYSTEM OVERVIEW
# =========================================================

st.markdown("""
<div class="section-title">
🚀 System Overview
</div>
""", unsafe_allow_html=True)

st.info("""
The XSMELL Framework combines Machine Learning, Explainable AI,
and Refactoring Recommendation techniques into a unified platform
for detecting and analyzing software code smells.

This system was developed as an AI-assisted software engineering
solution capable of:
- Detecting code smell patterns
- Predicting severity levels
- Explaining predictions using SHAP
- Suggesting refactoring actions
- Generating automated analytical reports
""")

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🧭 Navigation")

st.sidebar.success("Select a module below:")

st.sidebar.markdown("""
- 📊 Dashboard  
- 🔎 Prediction  
- 🧠 SHAP Analysis  
- 📄 Report Generator  
""")

st.sidebar.markdown("---")

st.sidebar.info("""
XSMELL Framework  
Version 1.0
""")

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
XSMELL Framework © 2026 | AI-Based Code Smell Detection and Refactoring System
</div>
""", unsafe_allow_html=True)