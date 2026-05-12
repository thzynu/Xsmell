# XSmell Framework
## An Explainable Machine Learning Framework for Code Smell Detection and Refactoring Recommendation

---

## Project Overview

XSmell is an AI-powered framework that detects software code smells, classifies their severity, predicts post-refactoring complexity, and recommends suitable refactoring strategies automatically.

The system combines:
- **XGBoost** — Multi-class classification and regression
- **SHAP (TreeSHAP)** — Explainable AI for feature attribution
- **FastAPI** — REST API endpoint
- **Streamlit** — Interactive web dashboard

Developed as a Graduation Thesis (KLTN) at the University of Economics Ho Chi Minh City (UEH).
**Supervisor:** Dr. Nguyen Quoc Hung | **Author:** Nguyen Tran Thanh Vy — SE0001 K49

**Dataset:** https://www.kaggle.com/datasets/mirzayasirabdullah07/code-smells-and-refactoring-dataset-120k

---

## Key Results

| Metric | Value |
|---|---|
| Detection (macro F1) | **92.3%** (15 smell types) |
| SHAP Fidelity | **r = 0.94** |
| Refactoring Accuracy (+XAI) | **+34%** vs. black-box |
| Decision Time Reduction | **-41%** |
| Cohen's d | **1.47 [0.78, 2.14]** |

---

## Main Features

### 1. Code Smell Type Detection (15 types)
Shotgun Surgery, Inappropriate Intimacy, Lazy Class, Large Class,
Speculative Generality, Long Method, Primitive Obsession, Data Clumps,
Temporary Field, Duplicated Code, Switch Statements, Dead Code,
Feature Envy, God Class, Message Chains

### 2. Severity Classification
Minor / Major / Critical

### 3. Post-Refactor Complexity Prediction
Predict `post_refactor_complexity` using XGBoost Regressor.
Metrics: MAE, RMSE, R²

### 4. Refactoring Recommendation
Automatically suggest refactoring strategies:
- Extract Method / Extract Class
- Move Method / Move Field
- Replace Conditional with Polymorphism
- Encapsulate Fields
- Inline Class / Collapse Hierarchy
- Hide Delegate / Remove Middle Man

### 5. Explainable AI (SHAP)
Visualize global and local feature importance via TreeSHAP.

---

# Project Structure

XSmell/
│
├── app.py                          # Streamlit home page
│
├── pages/
│   ├── Dashboard.py                # Project-level analytics
│   ├── Prediction.py               # Single-instance prediction
│   ├── SHAP_Analysis.py            # SHAP explainability interface
│   └── Report.py                   # Report generation
│
├── models/
│   ├── xgboost_model.pkl           # Severity classifier
│   ├── xgb_smell_type_model.pkl    # Smell type classifier
│   ├── xgb_regressor.pkl           # Post-refactor complexity regressor
│   ├── scaler.pkl                  # Scaler for severity model
│   ├── scaler_smell_type.pkl       # Scaler for smell type model
│   ├── scaler_regression.pkl       # Scaler for regression model
│   ├── encoders.pkl                # Label encoder for severity
│   └── smell_type_encoder.pkl      # Label encoder for smell types
│
├── dataset/
│   └── code_smells_refactoring_dataset_120k.csv
│
├── data/
│   └── test_metrics.csv            # Sample input for batch prediction
│
├── results/
│   ├── prediction_results.csv      # Saved prediction outputs
│   └── final_report.txt            # Generated report
│
├── images/
│   ├── shap_feature_importance.png
│   ├── shap_summary_plot.png
│   ├── confusion_matrix.png
│   ├── confusion_matrix_smell_type.png
│   ├── correlation_matrix.png
│   ├── feature_importance.png
│   ├── feature_importance_smell_type.png
│   ├── feature_importance_regression.png
│   ├── prediction_scatter.png
│   └── prediction_scatter_regression.png
│
├── logs/
│   └── xsmell.log                  # Runtime logs
│
├── utils/
│   └── preprocessing.py            # Shared preprocessing utilities
│
├── train_model.py                  # Train severity classifier
├── train_smell_type_model.py       # Train smell type classifier
├── train_regression_model.py       # Train regression model
│
├── predict_pipeline.py             # CLI single prediction
├── batch_predict.py                # Batch prediction from CSV
├── evaluation_metrics.py           # Model evaluation
├── visualization.py                # Chart generation
├── report_generator.py             # Text report generation
├── export_report.py                # Export to .xlsx and .txt
├── model_versioning.py             # Model backup with timestamps
├── logging_config.py               # Logging configuration
├── exception_handler.py            # Safe execution wrapper
│
├── api.py                          # FastAPI REST endpoint
├── config.py                       # Centralized configuration
├── main.py                         # CLI menu controller
│
├── sample_input.csv                # Sample input data
├── sample_output.csv               # Sample output data
├── test_api.py                     # API testing script
├── requirements.txt                # Dependencies
└── README.md

---

## Installation

```bash
# Clone repository
git clone https://github.com/[username]/XSmell.git
cd XSmell

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

```bash
# Run Streamlit web app
streamlit run app.py

# CLI single prediction
python predict_pipeline.py

# Batch prediction from CSV
python batch_predict.py

# Run FastAPI endpoint
uvicorn api:app --reload

# CLI menu (train / predict / report)
python main.py

# Train models
python train_model.py
python train_smell_type_model.py
python train_regression_model.py
```

---

## API Endpoint
POST /predict
Content-Type: application/json
Response:
{
"predicted_smell_type": "God Class",
"predicted_severity": "Major",
"refactoring_suggestion": "Apply Extract Class (Recommended refactoring)"
}

---

## Tech Stack

| Component | Technology |
|---|---|
| ML Models | XGBoost 2.0 |
| Explainability | SHAP 0.44 |
| Web Interface | Streamlit 1.32 |
| REST API | FastAPI 0.109 |
| Data Processing | pandas, scikit-learn |
| Visualization | matplotlib, plotly |
| Language | Python 3.11 |

---

## License
MIT License