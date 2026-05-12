from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd


# ==========================================
# FASTAPI INITIALIZATION
# ==========================================

app = FastAPI(
    title="XSMELL API",
    description="AI-Based Code Smell Detection and Refactoring Recommendation API",
    version="1.0.0"
)


# ==========================================
# LOAD MODELS
# ==========================================

print("Loading models...")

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

print("Models loaded successfully.")


# ==========================================
# REQUEST SCHEMA
# ==========================================

class PredictionInput(BaseModel):

    lines_of_code: float
    cyclomatic_complexity: float
    num_methods: float
    num_classes: float
    pre_refactor_complexity: float
    post_refactor_complexity: float
    technical_debt_minutes: float
    maintainability_index: float
    bug_prone_score: float
    developer_experience_years: float


# ==========================================
# HOME ROUTE
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Welcome to XSMELL API",
        "status": "running"
    }


# ==========================================
# PREDICTION ROUTE
# ==========================================

@app.post("/predict")
def predict(data: PredictionInput):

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
        data.lines_of_code,
        data.cyclomatic_complexity,
        data.num_methods,
        data.num_classes,
        data.pre_refactor_complexity,
        data.post_refactor_complexity,
        data.technical_debt_minutes,
        data.maintainability_index,
        data.bug_prone_score,
        data.developer_experience_years
    ]], columns=feature_columns)


    # ==========================================
    # PREDICT SMELL TYPE
    # ==========================================

    X_scaled_type = scaler_type.transform(X)

    smell_type_encoded = smell_type_model.predict(
        X_scaled_type
    )

    predicted_smell_type = (
        label_encoder_type.inverse_transform(
            smell_type_encoded
        )[0]
    )


    # ==========================================
    # PREDICT SEVERITY
    # ==========================================

    X_scaled_severity = scaler_severity.transform(X)

    severity_encoded = severity_model.predict(
        X_scaled_severity
    )

    predicted_severity = (
        label_encoder_severity.inverse_transform(
            severity_encoded
        )[0]
    )


    # ==========================================
    # REFACTORING RULES
    # ==========================================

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

    if predicted_severity == "Critical":

        suggestion += (
            " (High priority refactoring required)"
        )

    elif predicted_severity == "Major":

        suggestion += (
            " (Recommended refactoring)"
        )

    else:

        suggestion += (
            " (Low priority)"
        )


    # ==========================================
    # RESPONSE
    # ==========================================

    return {

        "predicted_smell_type": predicted_smell_type,

        "predicted_severity": predicted_severity,

        "refactoring_suggestion": suggestion
    }