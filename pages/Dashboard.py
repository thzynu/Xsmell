import streamlit as st
import pandas as pd
import plotly.express as px
import os

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="XSMELL Dashboard",
    page_icon="📊",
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
    border-radius: 22px;
    box-shadow: 0px 5px 18px rgba(0,0,0,0.08);
    border: 1px solid #E5E7EB;
    text-align: center;
    transition: 0.3s;
}

.metric-card:hover {
    transform: translateY(-5px);
}

.metric-number {
    font-size: 40px;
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
    border-radius: 24px;
    box-shadow: 0px 5px 20px rgba(0,0,0,0.08);
    border: 1px solid #E5E7EB;
    margin-top: 25px;
}

.section-title {
    font-size: 30px;
    font-weight: 700;
    color: #111827;
    margin-bottom: 20px;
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
📊 XSMELL Analytics Dashboard
</div>

<div class="sub-title">
Interactive AI Dashboard for Monitoring Code Smell Predictions,
Severity Analysis, and Refactoring Insights
</div>
""", unsafe_allow_html=True)

# =========================================================
# FILE PATHS
# =========================================================

RESULT_FILE = "results/prediction_results.csv"
REPORT_FILE = "results/final_report.txt"

# =========================================================
# LOAD DATA
# =========================================================

if os.path.exists(RESULT_FILE):

    df = pd.read_csv(RESULT_FILE)

    # =====================================================
    # METRICS
    # =====================================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number">{len(df):,}</div>
            <div class="metric-label">Prediction Records</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        smell_count = (
            df["predicted_smell_type"].nunique()
            if "predicted_smell_type" in df.columns
            else 0
        )

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number">{smell_count}</div>
            <div class="metric-label">Smell Types</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        severity_count = (
            df["predicted_severity"].nunique()
            if "predicted_severity" in df.columns
            else 0
        )

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-number">{severity_count}</div>
            <div class="metric-label">Severity Levels</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-number">AI</div>
            <div class="metric-label">Prediction Engine</div>
        </div>
        """, unsafe_allow_html=True)

    # =====================================================
    # CHARTS
    # =====================================================

    col5, col6 = st.columns(2)

    # =====================================================
    # SMELL DISTRIBUTION
    # =====================================================

    with col5:

        st.markdown("""
        <div class="section-card">
        <div class="section-title">
        🧠 Code Smell Distribution
        </div>
        """, unsafe_allow_html=True)

        if "predicted_smell_type" in df.columns:

            smell_counts = (
                df["predicted_smell_type"]
                .value_counts()
                .reset_index()
            )

            smell_counts.columns = [
                "Code Smell",
                "Count"
            ]

            fig1 = px.bar(
                smell_counts,
                x="Code Smell",
                y="Count",
                color="Count",
                text="Count",
                template="plotly_white"
            )

            fig1.update_layout(
                height=500,
                xaxis_title="Code Smell Type",
                yaxis_title="Frequency"
            )

            st.plotly_chart(
                fig1,
                use_container_width=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================
    # SEVERITY DISTRIBUTION
    # =====================================================

    with col6:

        st.markdown("""
        <div class="section-card">
        <div class="section-title">
        ⚠️ Severity Level Distribution
        </div>
        """, unsafe_allow_html=True)

        if "predicted_severity" in df.columns:

            severity_counts = (
                df["predicted_severity"]
                .value_counts()
                .reset_index()
            )

            severity_counts.columns = [
                "Severity",
                "Count"
            ]

            fig2 = px.pie(
                severity_counts,
                names="Severity",
                values="Count",
                hole=0.5,
                template="plotly_white"
            )

            fig2.update_layout(
                height=500
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================
    # TABLE
    # =====================================================

    st.markdown("""
    <div class="section-card">
    <div class="section-title">
    📄 Detailed Prediction Results
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        df,
        use_container_width=True,
        height=450
    )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Prediction Results",
        data=csv,
        file_name="prediction_results.csv",
        mime="text/csv"
    )

    st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================
    # FINAL REPORT
    # =====================================================

    st.markdown("""
    <div class="section-card">
    <div class="section-title">
    📝 Final AI Report
    </div>
    """, unsafe_allow_html=True)

    if os.path.exists(REPORT_FILE):

        with open(
            REPORT_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            report_content = file.read()

        st.text_area(
            "Generated Report",
            report_content,
            height=350
        )

        st.download_button(
            label="⬇ Download Final Report",
            data=report_content,
            file_name="final_report.txt",
            mime="text/plain"
        )

    else:

        st.warning(
            "final_report.txt not found."
        )

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# FILE NOT FOUND
# =========================================================

else:

    st.error(
        "prediction_results.csv not found. Please run batch_predict.py first."
    )

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🧭 Dashboard Navigation")

st.sidebar.success("XSMELL Analytics System")

st.sidebar.markdown("""
### 📌 Dashboard Features

- Interactive Charts  
- Severity Analytics  
- Prediction Monitoring  
- CSV Export  
- AI Report Viewer  
- Real-Time Insights
""")

st.sidebar.markdown("---")

st.sidebar.info("""
XSMELL Framework  
Analytics Dashboard
""")

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
XSMELL Framework © 2026 | AI-Based Analytics and Visualization Dashboard
</div>
""", unsafe_allow_html=True)