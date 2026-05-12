# ==========================================
# XSMELL PREPROCESSING MODULE
# Shared utilities for prediction pipeline
# Author: Tran Thanh Vy
# ==========================================

import joblib
import pandas as pd


# ==========================================
# FEATURE COLUMNS (GLOBAL CONFIG)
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
# LOAD ALL MODELS
# ==========================================

def load_models():

    print("Loading AI models...")

    smell_type_model = joblib.load(
        "models/xgb_smell_type_model.pkl"
    )

    severity_model = joblib.load(
        "models/xgboost_model.pkl"
    )

    regression_model = joblib.load(
        "models/xgb_regressor.pkl"
    )

    print("Models loaded successfully.")

    return (

        smell_type_model,
        severity_model,
        regression_model

    )


# ==========================================
# LOAD SCALERS
# ==========================================

def load_scalers():

    print("Loading scalers...")

    scaler_smell_type = joblib.load(
        "models/scaler_smell_type.pkl"
    )

    scaler_severity = joblib.load(
        "models/scaler.pkl"
    )

    scaler_regression = joblib.load(
        "models/scaler_regression.pkl"
    )

    print("Scalers loaded successfully.")

    return (

        scaler_smell_type,
        scaler_severity,
        scaler_regression

    )


# ==========================================
# LOAD ENCODERS
# ==========================================

def load_encoders():

    print("Loading encoders...")

    smell_type_encoder = joblib.load(
        "models/smell_type_encoder.pkl"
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

    print("Encoders loaded successfully.")

    return (

        smell_type_encoder,
        severity_encoder

    )


# ==========================================
# CREATE INPUT DATAFRAME
# ==========================================

def create_input_dataframe(input_dict):

    df = pd.DataFrame(

        [input_dict],

        columns=FEATURE_COLUMNS

    )

    return df


# ==========================================
# PREDICT SMELL TYPE
# ==========================================

def predict_smell_type(

    df,
    model,
    scaler,
    encoder

):

    df_scaled = scaler.transform(df)

    prediction_encoded = model.predict(df_scaled)

    prediction_label = encoder.inverse_transform(

        prediction_encoded

    )[0]

    return prediction_label


# ==========================================
# PREDICT SEVERITY LEVEL
# ==========================================

def predict_severity(

    df,
    model,
    scaler,
    encoder

):

    df_scaled = scaler.transform(df)

    prediction_encoded = model.predict(

        df_scaled

    )

    prediction_label = encoder.inverse_transform(

        prediction_encoded

    )[0]

    return prediction_label


# ==========================================
# PREDICT POST REFACTOR COMPLEXITY
# ==========================================

def predict_regression_score(

    df,
    model,
    scaler

):

    df_scaled = scaler.transform(df)

    prediction_value = model.predict(

        df_scaled

    )[0]

    return round(

        float(prediction_value),

        2

    )


# ==========================================
# REFACTORING SUGGESTION ENGINE
# ==========================================

def suggest_refactoring(

    smell_type,
    severity

):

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

        smell_type,

        "Manual review recommended"

    )

    if severity == "Critical":

        suggestion += \
        " (High priority refactoring required)"

    elif severity == "Major":

        suggestion += \
        " (Recommended refactoring)"

    else:

        suggestion += \
        " (Low priority)"

    return suggestion