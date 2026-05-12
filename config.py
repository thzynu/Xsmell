# ==========================================
# XSMELL CONFIGURATION FILE
# Centralized settings for whole project
# Author: Tran Thanh Vy
# ==========================================

import os


# ==========================================
# PROJECT ROOT
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ==========================================
# FOLDER PATHS
# ==========================================

DATASET_FOLDER = os.path.join(
    BASE_DIR,
    "dataset"
)

DATA_FOLDER = os.path.join(
    BASE_DIR,
    "data"
)

MODEL_FOLDER = os.path.join(
    BASE_DIR,
    "models"
)

RESULT_FOLDER = os.path.join(
    BASE_DIR,
    "results"
)

IMAGE_FOLDER = os.path.join(
    BASE_DIR,
    "images"
)

PAGES_FOLDER = os.path.join(
    BASE_DIR,
    "pages"
)

UTILS_FOLDER = os.path.join(
    BASE_DIR,
    "utils"
)


# ==========================================
# DATA FILE PATHS
# ==========================================

MAIN_DATASET_PATH = os.path.join(
    DATASET_FOLDER,
    "code_smells_refactoring_dataset_120k.csv"
)

TEST_METRICS_PATH = os.path.join(
    DATA_FOLDER,
    "test_metrics.csv"
)

PREDICTION_RESULT_PATH = os.path.join(
    RESULT_FOLDER,
    "prediction_results.csv"
)

FINAL_REPORT_PATH = os.path.join(
    RESULT_FOLDER,
    "final_report.txt"
)


# ==========================================
# MODEL FILE PATHS
# ==========================================

SMELL_TYPE_MODEL_PATH = os.path.join(
    MODEL_FOLDER,
    "xgb_smell_type_model.pkl"
)

SEVERITY_MODEL_PATH = os.path.join(
    MODEL_FOLDER,
    "xgboost_model.pkl"
)

REGRESSION_MODEL_PATH = os.path.join(
    MODEL_FOLDER,
    "xgb_regressor.pkl"
)


# ==========================================
# SCALER FILE PATHS
# ==========================================

SMELL_TYPE_SCALER_PATH = os.path.join(
    MODEL_FOLDER,
    "scaler_smell_type.pkl"
)

SEVERITY_SCALER_PATH = os.path.join(
    MODEL_FOLDER,
    "scaler.pkl"
)

REGRESSION_SCALER_PATH = os.path.join(
    MODEL_FOLDER,
    "scaler_regression.pkl"
)


# ==========================================
# ENCODER FILE PATHS
# ==========================================

SMELL_TYPE_ENCODER_PATH = os.path.join(
    MODEL_FOLDER,
    "smell_type_encoder.pkl"
)

SEVERITY_ENCODER_PATH = os.path.join(
    MODEL_FOLDER,
    "encoders.pkl"
)


# ==========================================
# IMAGE OUTPUT PATHS
# ==========================================

CONFUSION_MATRIX_PATH = os.path.join(
    IMAGE_FOLDER,
    "confusion_matrix.png"
)

FEATURE_IMPORTANCE_PATH = os.path.join(
    IMAGE_FOLDER,
    "feature_importance.png"
)

REGRESSION_SCATTER_PATH = os.path.join(
    IMAGE_FOLDER,
    "prediction_scatter_regression.png"
)

CORRELATION_MATRIX_PATH = os.path.join(
    IMAGE_FOLDER,
    "correlation_matrix.png"
)


# ==========================================
# STREAMLIT SETTINGS
# ==========================================

APP_TITLE = "XSMELL AI"

APP_SUBTITLE = (
    "AI-Powered Code Smell Detection "
    "and Refactoring Recommendation System"
)

PAGE_LAYOUT = "centered"


# ==========================================
# FEATURE COLUMNS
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
# TARGET COLUMNS
# ==========================================

TARGET_SMELL_TYPE = "code_smell_type"

TARGET_SEVERITY = "smell_severity"

TARGET_REGRESSION = "post_refactor_complexity"


# ==========================================
# CREATE FOLDERS AUTOMATICALLY
# ==========================================

def create_project_folders():

    folders = [

        DATASET_FOLDER,
        DATA_FOLDER,
        MODEL_FOLDER,
        RESULT_FOLDER,
        IMAGE_FOLDER,
        PAGES_FOLDER,
        UTILS_FOLDER

    ]

    for folder in folders:

        os.makedirs(
            folder,
            exist_ok=True
        )


# ==========================================
# RUN AUTO CREATE
# ==========================================

create_project_folders()


# ==========================================
# DONE
# ==========================================

print("Config loaded successfully.")