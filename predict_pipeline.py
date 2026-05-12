# ==========================================
# XSMELL FULL AI PREDICTION PIPELINE
# AUTO-DETECT ENCODER VERSION
# ==========================================

import joblib
import pandas as pd

print("\n==============================")
print("XSMELL AI PREDICTION PIPELINE")
print("==============================\n")


# ===============================
# LOAD MODELS
# ===============================

print("Loading trained models...")

# models
smell_type_model = joblib.load("models/xgb_smell_type_model.pkl")
severity_model = joblib.load("models/xgboost_model.pkl")

# scalers
scaler_type = joblib.load("models/scaler_smell_type.pkl")
scaler_severity = joblib.load("models/scaler.pkl")

# encoders
label_encoder_type = joblib.load("models/smell_type_encoder.pkl")

encoders_dict = joblib.load("models/encoders.pkl")

# auto detect severity encoder
label_encoder_severity = None

for value in encoders_dict.values():
    if hasattr(value, "inverse_transform"):
        label_encoder_severity = value
        break

if label_encoder_severity is None:
    raise Exception("Severity encoder not found inside encoders.pkl")

print("Models loaded successfully.\n")


# ===============================
# USER INPUT
# ===============================

print("Enter code metrics:\n")

lines_of_code = float(input("Lines of code: "))
cyclomatic_complexity = float(input("Cyclomatic complexity: "))
num_methods = float(input("Number of methods: "))
num_classes = float(input("Number of classes: "))
pre_refactor_complexity = float(input("Pre-refactor complexity: "))
post_refactor_complexity = float(input("Post-refactor complexity: "))
technical_debt_minutes = float(input("Technical debt (minutes): "))
maintainability_index = float(input("Maintainability index: "))
bug_prone_score = float(input("Bug prone score: "))
developer_experience_years = float(input("Developer experience (years): "))


# ===============================
# CREATE INPUT DATAFRAME
# ===============================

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


# ===============================
# PREDICT SMELL TYPE
# ===============================

print("\nPredicting smell type...")

X_scaled_type = scaler_type.transform(X)

predicted_smell_type_encoded = smell_type_model.predict(X_scaled_type)

predicted_smell_type = label_encoder_type.inverse_transform(
    predicted_smell_type_encoded
)[0]


# ===============================
# PREDICT SEVERITY
# ===============================

print("Predicting smell severity...")

X_scaled_severity = scaler_severity.transform(X)

predicted_severity_encoded = severity_model.predict(X_scaled_severity)

predicted_severity = label_encoder_severity.inverse_transform(
    predicted_severity_encoded
)[0]


# ===============================
# REFACTORING SUGGESTION ENGINE
# ===============================

def suggest_refactoring(smell_type, severity):

    rules = {

        "Long Method": "Apply Extract Method",
        "God Class": "Apply Extract Class",
        "Feature Envy": "Move Method",
        "Data Class": "Encapsulate Fields",
        "Shotgun Surgery": "Move Method",
        "Duplicate Code": "Extract Method",
        "Large Class": "Extract Class",
        "Lazy Class": "Inline Class",
        "Switch Statements": "Replace with Polymorphism",
        "Temporary Field": "Introduce Parameter Object",
        "Message Chains": "Hide Delegate",
        "Middle Man": "Remove Middle Man",
        "Primitive Obsession": "Replace Data Value with Object",
        "Speculative Generality": "Collapse Hierarchy",
        "Refused Bequest": "Replace Inheritance with Delegation"
    }

    suggestion = rules.get(smell_type, "Manual review recommended")

    if severity == "Critical":
        suggestion += " (High priority refactoring required)"

    elif severity == "Major":
        suggestion += " (Recommended refactoring)"

    else:
        suggestion += " (Low priority)"

    return suggestion


refactoring_advice = suggest_refactoring(
    predicted_smell_type,
    predicted_severity
)


# ===============================
# FINAL OUTPUT
# ===============================

print("\n==============================")
print("PREDICTION RESULT")
print("==============================")

print(f"Predicted Code Smell Type: {predicted_smell_type}")
print(f"Predicted Severity Level: {predicted_severity}")
print(f"Suggested Refactoring: {refactoring_advice}")

print("\nPipeline execution completed successfully.")