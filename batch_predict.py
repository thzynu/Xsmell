# ==========================================
# XSMELL BATCH PREDICTION PIPELINE
# Predict smell type + severity from CSV
# ==========================================

import joblib
import pandas as pd


print("\n==============================")
print("XSMELL BATCH PREDICTION SYSTEM")
print("==============================\n")


# ===============================
# LOAD MODELS
# ===============================

print("Loading trained models...")

smell_type_model = joblib.load("models/xgb_smell_type_model.pkl")

severity_model = joblib.load("models/xgboost_model.pkl")

scaler_type = joblib.load("models/scaler_smell_type.pkl")

scaler_severity = joblib.load("models/scaler.pkl")

label_encoder_type = joblib.load("models/smell_type_encoder.pkl")

encoders_dict = joblib.load("models/encoders.pkl")

label_encoder_severity = list(encoders_dict.values())[0]


print("Models loaded successfully.\n")


# ===============================
# LOAD DATASET
# ===============================

INPUT_FILE = "data/test_metrics.csv"

print(f"Loading dataset: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)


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


X = df[feature_columns]


# ===============================
# PREDICT SMELL TYPE
# ===============================

print("Predicting smell type...")

X_scaled_type = scaler_type.transform(X)

smell_type_encoded = smell_type_model.predict(
    X_scaled_type
)

smell_type = label_encoder_type.inverse_transform(
    smell_type_encoded
)


# ===============================
# PREDICT SEVERITY
# ===============================

print("Predicting smell severity...")

X_scaled_severity = scaler_severity.transform(X)

severity_encoded = severity_model.predict(
    X_scaled_severity
)

severity = label_encoder_severity.inverse_transform(
    severity_encoded
)


# ===============================
# ADD RESULTS TO DATAFRAME
# ===============================

df["predicted_smell_type"] = smell_type

df["predicted_severity"] = severity


# ===============================
# SAVE OUTPUT
# ===============================

OUTPUT_FILE = "results/prediction_results.csv"

df.to_csv(OUTPUT_FILE, index=False)


print("\nPrediction completed successfully!")

print(f"Results saved to: {OUTPUT_FILE}")