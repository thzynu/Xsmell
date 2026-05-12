import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    mean_squared_error
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
import numpy as np
import os


# ==========================================
# START
# ==========================================

print("\n===================================")
print("XSMELL VISUALIZATION STARTED")
print("===================================\n")


# ==========================================
# CREATE IMAGE FOLDER
# ==========================================

os.makedirs("images", exist_ok=True)


# ==========================================
# LOAD DATASET
# ==========================================

print("Loading dataset...")

df = pd.read_csv(
    "dataset/code_smells_refactoring_dataset_120k.csv"
)

print("Dataset loaded successfully.")
print("Shape:", df.shape)


# ==========================================
# LOAD MODELS
# ==========================================

print("\nLoading models...")

severity_model = joblib.load(
    "models/xgboost_model.pkl"
)

smell_type_model = joblib.load(
    "models/xgb_smell_type_model.pkl"
)

regression_model = joblib.load(
    "models/xgb_regression_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

scaler_type = joblib.load(
    "models/scaler_smell_type.pkl"
)

scaler_regression = joblib.load(
    "models/scaler_regression.pkl"
)

encoders_dict = joblib.load(
    "models/encoders.pkl"
)

smell_type_encoder = joblib.load(
    "models/smell_type_encoder.pkl"
)

label_encoder = list(
    encoders_dict.values()
)[0]

print("All models loaded successfully.")


# ==========================================
# FEATURE COLUMNS
# ==========================================

drop_columns = [
    "project_id",
    "file_name",
    "language",
    "framework",
    "refactoring_applied",
    "refactoring_suggested"
]

existing_cols = [
    col for col in drop_columns
    if col in df.columns
]

df = df.drop(columns=existing_cols)


# ==========================================
# 1. CONFUSION MATRIX
# ==========================================

print("\nGenerating Confusion Matrix...")

X_severity = df.drop(
    columns=[
        "smell_severity",
        "code_smell_type"
    ]
)

y_severity = df["smell_severity"]

X_scaled = scaler.transform(X_severity)

y_pred = severity_model.predict(X_scaled)

cm = confusion_matrix(
    y_severity,
    y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_
)

disp.plot()

plt.title("Confusion Matrix - Smell Severity")

plt.savefig(
    "images/confusion_matrix.png",
    bbox_inches="tight"
)

plt.close()

print("Saved: images/confusion_matrix.png")


# ==========================================
# 2. FEATURE IMPORTANCE
# ==========================================

print("\nGenerating Feature Importance...")

importance = severity_model.feature_importances_

features = X_severity.columns

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
}).sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig(
    "images/feature_importance.png",
    bbox_inches="tight"
)

plt.close()

print("Saved: images/feature_importance.png")


# ==========================================
# 3. REGRESSION ERROR PLOT
# ==========================================

print("\nGenerating Regression Error Plot...")

regression_columns = [
    "lines_of_code",
    "cyclomatic_complexity",
    "num_methods",
    "num_classes",
    "pre_refactor_complexity",
    "maintainability_index",
    "developer_experience_years"
]

target_column = "technical_debt_minutes"

X_reg = df[regression_columns]
y_reg = df[target_column]

X_reg_scaled = scaler_regression.transform(
    X_reg
)

y_reg_pred = regression_model.predict(
    X_reg_scaled
)

plt.figure(figsize=(8, 6))

plt.scatter(
    y_reg,
    y_reg_pred,
    alpha=0.3
)

plt.xlabel("Actual")
plt.ylabel("Predicted")

plt.title(
    "Regression Prediction Error Plot"
)

plt.savefig(
    "images/regression_error_plot.png",
    bbox_inches="tight"
)

plt.close()

print("Saved: images/regression_error_plot.png")


# ==========================================
# DONE
# ==========================================

print("\n===================================")
print("VISUALIZATION COMPLETED SUCCESSFULLY")
print("===================================\n")