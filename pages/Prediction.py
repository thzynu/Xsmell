import streamlit as st
import joblib
import pandas as pd
import plotly.graph_objects as go

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="XSMELL Prediction",
    page_icon="🔎",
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

.section-card {
    background: white;
    padding: 30px;
    border-radius: 24px;
    box-shadow: 0px 5px 20px rgba(0,0,0,0.08);
    border: 1px solid #E5E7EB;
    margin-top: 20px;
}

.section-title {
    font-size: 30px;
    font-weight: 700;
    color: #111827;
    margin-bottom: 20px;
}

.result-card {
    background: linear-gradient(135deg, #2563EB, #1E40AF);
    padding: 30px;
    border-radius: 24px;
    color: white;
    box-shadow: 0px 8px 25px rgba(37,99,235,0.3);
}

.result-title {
    font-size: 20px;
    opacity: 0.9;
}

.result-value {
    font-size: 34px;
    font-weight: 700;
    margin-top: 10px;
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
🔎 XSMELL Prediction Engine
</div>

<div class="sub-title">
AI-Powered Prediction System for Code Smell Detection,
Severity Classification, and Refactoring Recommendation
</div>
""", unsafe_allow_html=True)

# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    smell_type_model = joblib.load(
        "models/xgb_smell_type_model.pkl"
    )

    severity_model = joblib.load(
        "models/xgboost_model.pkl"
    )

    scaler_type = joblib.load(
        "models/scaler_smell_type.pkl"
    )

    scaler_severity = joblib.load(
        "models/scaler.pkl"
    )

    label_encoder_type = joblib.load(
        "models/smell_type_encoder.pkl"
    )

    encoders_dict = joblib.load(
        "models/encoders.pkl"
    )

    label_encoder_severity = list(
        encoders_dict.values()
    )[0]

    return (
        smell_type_model,
        severity_model,
        scaler_type,
        scaler_severity,
        label_encoder_type,
        label_encoder_severity
    )

(
    smell_type_model,
    severity_model,
    scaler_type,
    scaler_severity,
    label_encoder_type,
    label_encoder_severity
) = load_models()

# =========================================================
# INPUT SECTION
# =========================================================

st.markdown("""
<div class="section-card">
<div class="section-title">
⚙️ Input Software Metrics
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:

    lines_of_code = st.number_input(
        "Lines of Code",
        min_value=0,
        value=500
    )

    cyclomatic_complexity = st.number_input(
        "Cyclomatic Complexity",
        min_value=0,
        value=20
    )

    num_methods = st.number_input(
        "Number of Methods",
        min_value=0,
        value=15
    )

    num_classes = st.number_input(
        "Number of Classes",
        min_value=0,
        value=3
    )

    pre_refactor_complexity = st.number_input(
        "Pre-refactor Complexity",
        min_value=0,
        value=25
    )

with col2:

    post_refactor_complexity = st.number_input(
        "Post-refactor Complexity",
        min_value=0,
        value=10
    )

    technical_debt_minutes = st.number_input(
        "Technical Debt (minutes)",
        min_value=0,
        value=120
    )

    maintainability_index = st.number_input(
        "Maintainability Index",
        min_value=0,
        value=65
    )

    bug_prone_score = st.number_input(
        "Bug Prone Score",
        min_value=0.0,
        value=0.75
    )

    developer_experience_years = st.number_input(
        "Developer Experience (years)",
        min_value=0,
        value=3
    )

predict_button = st.button(
    "🚀 Run AI Prediction",
    use_container_width=True
)

st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# PREDICTION
# =========================================================

if predict_button:

    feature_columns = [

        "lines_of_code",
        "cyclomatic_complexity",
        "num_methods",
        "num_classes",
        "pre_refactor_complexity",
        "post_refactor_complexity",
        "technical_debt_minutes",
        "maintainability_index",
        "bug_prone_score",
        "developer_experience_years"
    ]

    X = pd.DataFrame([[

        lines_of_code,
        cyclomatic_complexity,
        num_methods,
        num_classes,
        pre_refactor_complexity,
        post_refactor_complexity,
        technical_debt_minutes,
        maintainability_index,
        bug_prone_score,
        developer_experience_years

    ]], columns=feature_columns)

    # =====================================================
    # SMELL TYPE
    # =====================================================

    X_scaled_type = scaler_type.transform(X)

    predicted_smell_type_encoded = (
        smell_type_model.predict(
            X_scaled_type
        )
    )

    predicted_smell_type = (
        label_encoder_type.inverse_transform(
            predicted_smell_type_encoded
        )[0]
    )

    # =====================================================
    # SEVERITY
    # =====================================================

    X_scaled_severity = scaler_severity.transform(X)

    predicted_severity_encoded = (
        severity_model.predict(
            X_scaled_severity
        )
    )

    predicted_severity = (
        label_encoder_severity.inverse_transform(
            predicted_severity_encoded
        )[0]
    )

    # =====================================================
    # REFACTORING RULES
    # =====================================================

    rules = {

        "Long Method": "Apply Extract Method",
        "God Class": "Apply Extract Class",
        "Feature Envy": "Move Method",
        "Data Class": "Encapsulate Fields",
        "Shotgun Surgery": "Move Method",
        "Duplicate Code": "Extract Method",
        "Large Class": "Extract Class",
        "Lazy Class": "Inline Class",
        "Switch Statements":
        "Replace with Polymorphism",
        "Temporary Field":
        "Introduce Parameter Object",
        "Message Chains":
        "Hide Delegate",
        "Middle Man":
        "Remove Middle Man",
        "Primitive Obsession":
        "Replace Data Value with Object",
        "Speculative Generality":
        "Collapse Hierarchy",
        "Refused Bequest":
        "Replace Inheritance with Delegation"
    }

    suggestion = rules.get(
        predicted_smell_type,
        "Manual review recommended"
    )

    # =====================================================
    # RESULT SECTION
    # =====================================================

    st.markdown("""
    <div class="section-card">
    <div class="section-title">
    📊 AI Prediction Results
    </div>
    """, unsafe_allow_html=True)

    col3, col4, col5 = st.columns(3)

    with col3:

        st.markdown(f"""
        <div class="result-card">
            <div class="result-title">
            Predicted Smell Type
            </div>

            <div class="result-value">
            {predicted_smell_type}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col4:

        st.markdown(f"""
        <div class="result-card">
            <div class="result-title">
            Severity Level
            </div>

            <div class="result-value">
            {predicted_severity}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col5:

        st.markdown(f"""
        <div class="result-card">
            <div class="result-title">
            Refactoring Action
            </div>

            <div class="result-value">
            {suggestion}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # =====================================================
    # VISUALIZATION
    # =====================================================

    st.markdown("""
    <div class="section-title">
    📈 Software Metrics Visualization
    </div>
    """, unsafe_allow_html=True)

    metric_names = [
        "LOC",
        "Complexity",
        "Methods",
        "Classes",
        "Tech Debt"
    ]

    metric_values = [
        lines_of_code,
        cyclomatic_complexity,
        num_methods,
        num_classes,
        technical_debt_minutes
    ]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=metric_names,
        y=metric_values
    ))

    fig.update_layout(
        template="plotly_white",
        height=450,
        title="Input Software Metrics",
        xaxis_title="Metric",
        yaxis_title="Value"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("</div>", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🧭 Prediction Module")

st.sidebar.success("AI Prediction System")

st.sidebar.markdown("""
### 📌 Features

- Code Smell Prediction  
- Severity Classification  
- Refactoring Recommendation  
- Interactive Visualization  
- AI Decision Support
""")

st.sidebar.markdown("---")

st.sidebar.info("""
XSMELL Framework  
Prediction Engine
""")

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
XSMELL Framework © 2026 | Intelligent Code Smell Prediction System
</div>
""", unsafe_allow_html=True)