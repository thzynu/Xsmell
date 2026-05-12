import matplotlib
matplotlib.use('Agg')
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import os

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="XSMELL SHAP Analysis",
    page_icon="🧠",
    layout="wide"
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
    font-size: 48px;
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
    padding: 25px;
    border-radius: 20px;
    box-shadow: 0px 5px 18px rgba(0,0,0,0.08);
    border: 1px solid #E5E7EB;
    text-align: center;
    transition: 0.3s;
}

.metric-card:hover {
    transform: translateY(-5px);
}

.metric-number {
    font-size: 38px;
    font-weight: bold;
    color: #2563EB;
}

.metric-label {
    font-size: 17px;
    color: #6B7280;
}

.section-card {
    background: white;
    padding: 30px;
    border-radius: 22px;
    box-shadow: 0px 5px 20px rgba(0,0,0,0.08);
    border: 1px solid #E5E7EB;
    margin-top: 25px;
}

.section-title {
    font-size: 30px;
    font-weight: 700;
    color: #111827;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    color: #6B7280;
    margin-top: 40px;
    font-size: 15px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# TITLE
# =========================================================

st.markdown("""
<div class="main-title">
🧠 XSMELL SHAP Analysis
</div>

<div class="sub-title">
Explainable AI Dashboard for Understanding Feature Importance and Model Decisions
</div>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODEL + DATA
# =========================================================

MODEL_PATH = "models/xgboost_model.pkl"
DATA_PATH = "dataset/code_smells_refactoring_dataset_120k.csv"

TARGET_COLUMN = "smell_severity"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
df = load_data()

# =========================================================
# PREPROCESS DATA
# =========================================================

DROP_COLUMNS = [
    "project_id",
    "file_name",
    "language",
    "framework",
    "refactoring_applied",
    "code_smell_type",
    "refactoring_suggested"
]

existing_cols = [col for col in DROP_COLUMNS if col in df.columns]
df = df.drop(columns=existing_cols)
X = df.drop(columns=[TARGET_COLUMN])

# =========================================================
# METRICS
# =========================================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-number">{len(df):,}</div>
        <div class="metric-label">Dataset Records</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-number">{X.shape[1]}</div>
        <div class="metric-label">Input Features</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-number">SHAP</div>
        <div class="metric-label">Explainability Engine</div>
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
# CONTROL PANEL
# =========================================================

st.markdown("""
<div class="section-card">
<div class="section-title">
⚙️ SHAP Configuration
</div>
""", unsafe_allow_html=True)

sample_size = st.slider(
    "Select number of samples for SHAP analysis",
    min_value=100,
    max_value=3000,
    value=500,
    step=100
)

X_sample = X.sample(n=sample_size, random_state=42)

generate = st.button("🚀 Generate SHAP Analysis")

st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# SHAP ANALYSIS
# =========================================================

if generate:

    with st.spinner("Generating SHAP explanations..."):
        explainer = shap.TreeExplainer(model)
        shap_explanation = explainer(X_sample)

        # multiclass: shape (n_samples, n_features, n_classes)
        # lay mean absolute across classes → shape (n_samples, n_features)
        if len(shap_explanation.values.shape) == 3:
            shap_vals_2d = np.mean(np.abs(shap_explanation.values), axis=2)
        else:
            shap_vals_2d = shap_explanation.values

    st.success("SHAP analysis completed successfully!")

    os.makedirs("images", exist_ok=True)

    # =====================================================
    # SUMMARY PLOT
    # =====================================================

    st.markdown("""
    <div class="section-card">
    <div class="section-title">
    📊 SHAP Summary Plot
    </div>
    """, unsafe_allow_html=True)

    fig1, ax1 = plt.subplots(figsize=(12, 7))
    shap.summary_plot(
        shap_vals_2d,
        X_sample,
        show=False
    )
    st.pyplot(fig1)

    fig1.savefig("images/shap_summary_plot.png", dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    with open("images/shap_summary_plot.png", "rb") as f:
        st.download_button(
            label="⬇ Download Summary Plot",
            data=f.read(),
            file_name="shap_summary_plot.png",
            mime="image/png"
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================
    # BAR PLOT
    # =====================================================

    st.markdown("""
    <div class="section-card">
    <div class="section-title">
    📈 SHAP Feature Importance
    </div>
    """, unsafe_allow_html=True)

    fig2, ax2 = plt.subplots(figsize=(12, 7))
    shap.summary_plot(
        shap_vals_2d,
        X_sample,
        plot_type="bar",
        show=False
    )
    st.pyplot(fig2)

    fig2.savefig("images/shap_feature_importance.png", dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    with open("images/shap_feature_importance.png", "rb") as f:
        st.download_button(
            label="⬇ Download Feature Importance Plot",
            data=f.read(),
            file_name="shap_feature_importance.png",
            mime="image/png"
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================
    # FEATURE TABLE
    # =====================================================

    st.markdown("""
    <div class="section-card">
    <div class="section-title">
    🧾 Feature Overview
    </div>
    """, unsafe_allow_html=True)

    feature_importance_df = pd.DataFrame({
        "Feature Name": X_sample.columns,
        "Mean |SHAP Value|": np.mean(np.abs(shap_vals_2d), axis=0)
    }).sort_values("Mean |SHAP Value|", ascending=False).reset_index(drop=True)

    st.dataframe(feature_importance_df, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🧭 Navigation")

st.sidebar.success("Explainable AI Module")

st.sidebar.markdown("""
### 📌 Features
- SHAP Summary Visualization
- Feature Importance Ranking
- Downloadable High-Resolution Charts
- Explainable AI Insights
- Interactive Sample Selection
""")

st.sidebar.markdown("---")

st.sidebar.info("""
XSMELL Framework  
Explainable AI System
""")

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
XSMELL Framework © 2026 | Explainable AI using SHAP and XGBoost
</div>
""", unsafe_allow_html=True)