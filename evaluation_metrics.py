# ==========================================
# XSMELL EVALUATION METRICS MODULE
# Evaluate Classification + Regression Models
# Author: Tran Thanh Vy
# ==========================================

import pandas as pd
import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# CONFIG
# ==========================================

DATA_PATH = "dataset/code_smells_refactoring_dataset_120k.csv"

print("\n===================================")
print("XSMELL MODEL EVALUATION STARTED")
print("===================================\n")


# ==========================================
# LOAD DATASET
# ==========================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")
print("Shape:", df.shape)


# ==========================================
# COMMON FEATURE COLUMNS
# (for smell type + severity)
# ==========================================

FEATURE_COLUMNS = [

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


# ==========================================
# REGRESSION FEATURE COLUMNS
# (must match train_regression_model.py)
# ==========================================

REGRESSION_FEATURE_COLUMNS = [

    "lines_of_code",
    "cyclomatic_complexity",
    "num_methods",
    "num_classes",
    "pre_refactor_complexity",
    "maintainability_index",
    "developer_experience_years"

]


# ==========================================
# LOAD MODELS + SCALERS + ENCODERS
# ==========================================

print("\nLoading models...")

# -----------------------------
# Smell Type Model
# -----------------------------

smell_type_model = joblib.load(
    "models/xgb_smell_type_model.pkl"
)

scaler_smell_type = joblib.load(
    "models/scaler_smell_type.pkl"
)

smell_type_encoder = joblib.load(
    "models/smell_type_encoder.pkl"
)

# -----------------------------
# Severity Model
# -----------------------------

severity_model = joblib.load(
    "models/xgboost_model.pkl"
)

scaler_severity = joblib.load(
    "models/scaler.pkl"
)

encoders_dict = joblib.load(
    "models/encoders.pkl"
)

severity_encoder = None

for value in encoders_dict.values():

    if hasattr(value, "inverse_transform"):

        severity_encoder = value
        break

if severity_encoder is None:

    raise Exception(
        "Severity encoder not found inside encoders.pkl"
    )

# -----------------------------
# Regression Model
# -----------------------------

regression_model = joblib.load(
    "models/xgb_regressor.pkl"
)

scaler_regression = joblib.load(
    "models/scaler_regression.pkl"
)

print("All models loaded successfully.")


# ==========================================
# EVALUATE CODE SMELL TYPE MODEL
# ==========================================

print("\n===================================")
print("EVALUATING CODE SMELL TYPE MODEL")
print("===================================\n")

X_smell = df[
    FEATURE_COLUMNS
]

y_smell_true = df[
    "code_smell_type"
]

X_smell_scaled = scaler_smell_type.transform(
    X_smell
)

y_smell_pred_encoded = smell_type_model.predict(
    X_smell_scaled
)

y_smell_pred = smell_type_encoder.inverse_transform(
    y_smell_pred_encoded
)

accuracy = accuracy_score(
    y_smell_true,
    y_smell_pred
)

precision = precision_score(
    y_smell_true,
    y_smell_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_smell_true,
    y_smell_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_smell_true,
    y_smell_pred,
    average="weighted",
    zero_division=0
)

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

print("\nClassification Report:\n")

print(
    classification_report(
        y_smell_true,
        y_smell_pred,
        zero_division=0
    )
)


# ==========================================
# EVALUATE SMELL SEVERITY MODEL
# ==========================================

print("\n===================================")
print("EVALUATING SMELL SEVERITY MODEL")
print("===================================\n")

X_severity = df[
    FEATURE_COLUMNS
]

y_severity_true = df[
    "smell_severity"
]

X_severity_scaled = scaler_severity.transform(
    X_severity
)

y_severity_pred_encoded = severity_model.predict(
    X_severity_scaled
)

y_severity_pred = severity_encoder.inverse_transform(
    y_severity_pred_encoded
)

accuracy = accuracy_score(
    y_severity_true,
    y_severity_pred
)

precision = precision_score(
    y_severity_true,
    y_severity_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_severity_true,
    y_severity_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_severity_true,
    y_severity_pred,
    average="weighted",
    zero_division=0
)

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

print("\nClassification Report:\n")

print(
    classification_report(
        y_severity_true,
        y_severity_pred,
        zero_division=0
    )
)


# ==========================================
# EVALUATE REGRESSION MODEL
# ==========================================

print("\n===================================")
print("EVALUATING REGRESSION MODEL")
print("===================================\n")

X_regression = df[
    REGRESSION_FEATURE_COLUMNS
]

y_regression_true = df[
    "post_refactor_complexity"
]

X_regression_scaled = scaler_regression.transform(
    X_regression
)

y_regression_pred = regression_model.predict(
    X_regression_scaled
)

mae = mean_absolute_error(
    y_regression_true,
    y_regression_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_regression_true,
        y_regression_pred
    )
)

r2 = r2_score(
    y_regression_true,
    y_regression_pred
)

print("MAE  :", round(mae, 4))
print("RMSE :", round(rmse, 4))
print("R²   :", round(r2, 4))


# ==========================================
# DONE
# ==========================================

print("\n===================================")
print("EVALUATION COMPLETED SUCCESSFULLY")
print("===================================\n")