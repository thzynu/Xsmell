import streamlit as st
import pandas as pd
import os
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="XSMELL Report",
    page_icon="📄",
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

.card {
    background: white;
    padding: 28px;
    border-radius: 24px;
    box-shadow: 0px 5px 20px rgba(0,0,0,0.08);
    border: 1px solid #E5E7EB;
    margin-bottom: 25px;
}

.metric-card {
    background: linear-gradient(135deg, #2563EB, #1D4ED8);
    padding: 28px;
    border-radius: 24px;
    color: white;
    text-align: center;
    box-shadow: 0px 8px 25px rgba(37,99,235,0.3);
}

.metric-title {
    font-size: 18px;
    opacity: 0.9;
}

.metric-value {
    font-size: 40px;
    font-weight: 800;
    margin-top: 10px;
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
📄 XSMELL AI Report Center
</div>

<div class="sub-title">
Comprehensive AI-generated software quality analysis,
prediction summary, and refactoring insights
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
    # OVERVIEW METRICS
    # =====================================================

    st.markdown("""
    <div class="section-title">
    📊 Report Overview
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
            Total Predictions
            </div>

            <div class="metric-value">
            {len(df)}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        smell_count = (
            df["predicted_smell_type"]
            .nunique()
            if "predicted_smell_type" in df.columns
            else 0
        )

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
            Smell Categories
            </div>

            <div class="metric-value">
            {smell_count}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        severity_count = (
            df["predicted_severity"]
            .nunique()
            if "predicted_severity" in df.columns
            else 0
        )

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">
            Severity Levels
            </div>

            <div class="metric-value">
            {severity_count}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # =====================================================
    # CHARTS
    # =====================================================

    chart_col1, chart_col2 = st.columns(2)

    # =====================================================
    # SMELL DISTRIBUTION
    # =====================================================

    with chart_col1:

        st.markdown("""
        <div class="card">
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
                "Smell Type",
                "Count"
            ]

            fig = px.bar(
                smell_counts,
                x="Smell Type",
                y="Count",
                text="Count"
            )

            fig.update_layout(
                template="plotly_white",
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================
    # SEVERITY DISTRIBUTION
    # =====================================================

    with chart_col2:

        st.markdown("""
        <div class="card">
        <div class="section-title">
        ⚠️ Severity Distribution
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
                hole=0.5
            )

            fig2.update_layout(
                template="plotly_white",
                height=450
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

    # =====================================================
    # DETAILED TABLE
    # =====================================================

    st.markdown("""
    <div class="card">
    <div class="section-title">
    📋 Detailed Prediction Results
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        df,
        use_container_width=True,
        height=450
    )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction Results",
        data=csv,
        file_name="prediction_results.csv",
        mime="text/csv"
    )

    st.markdown("</div>", unsafe_allow_html=True)

else:

    st.warning(
        "prediction_results.csv not found. Please run prediction process first."
    )

# =========================================================
# FINAL REPORT SECTION
# =========================================================

st.markdown("""
<div class="card">
<div class="section-title">
📝 AI Generated Final Report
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
        height=400
    )

    st.download_button(
        label="⬇️ Download Final Report",
        data=report_content,
        file_name="final_report.txt",
        mime="text/plain"
    )

else:

    st.info(
        "final_report.txt not found. Please run report_generator.py first."
    )

st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# INSIGHT SECTION
# =========================================================

st.markdown("""
<div class="card">
<div class="section-title">
💡 AI Report Insights
</div>
""", unsafe_allow_html=True)

st.write("""
### This report includes:

- AI-based code smell prediction analysis  
- Severity classification statistics  
- Refactoring recommendation overview  
- Software quality evaluation summary  
- Interactive visual analytics  
- Downloadable prediction reports  
- Explainable AI integration support  

The XSMELL framework combines machine learning,
interactive dashboards, and explainable AI
to support intelligent software maintenance decisions.
""")

st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("📄 Report Module")

st.sidebar.success("AI Report Center")

st.sidebar.markdown("""
### 📌 Features

- Prediction Summary  
- Visual Analytics  
- CSV Export  
- AI Report Generation  
- Interactive Dashboard  
- Software Insights
""")

st.sidebar.markdown("---")

st.sidebar.info("""
XSMELL Framework  
AI Report System
""")

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
XSMELL Framework © 2026 | Intelligent Software Quality Reporting Platform
</div>
""", unsafe_allow_html=True)