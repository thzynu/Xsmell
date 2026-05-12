# model_versioning.py

import os
import shutil
from datetime import datetime


# ==========================================
# START
# ==========================================

print("\n===================================")
print("XSMELL MODEL VERSIONING STARTED")
print("===================================\n")


# ==========================================
# CONFIG
# ==========================================

MODEL_FOLDER = "models"
BACKUP_FOLDER = "models_backup"


# ==========================================
# CREATE BACKUP FOLDER
# ==========================================

os.makedirs(BACKUP_FOLDER, exist_ok=True)


# ==========================================
# MODEL FILES TO VERSION
# ==========================================

model_files = [
    "xgboost_model.pkl",
    "xgb_smell_type_model.pkl",
    "xgb_regression_model.pkl",
    "scaler.pkl",
    "scaler_smell_type.pkl",
    "scaler_regression.pkl",
    "encoders.pkl",
    "smell_type_encoder.pkl"
]


# ==========================================
# VERSIONING PROCESS
# ==========================================

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

version_folder = os.path.join(
    BACKUP_FOLDER,
    f"version_{timestamp}"
)

os.makedirs(version_folder, exist_ok=True)

print("Creating model backup version...")
print("Version folder:", version_folder)
print()


for file_name in model_files:

    source_path = os.path.join(
        MODEL_FOLDER,
        file_name
    )

    if os.path.exists(source_path):

        destination_path = os.path.join(
            version_folder,
            file_name
        )

        shutil.copy2(
            source_path,
            destination_path
        )

        print(
            f"Copied: {file_name}"
        )

    else:

        print(
            f"Skipped (not found): {file_name}"
        )


# ==========================================
# VERSION LOG FILE
# ==========================================

log_file = os.path.join(
    BACKUP_FOLDER,
    "version_history.txt"
)

with open(
    log_file,
    "a",
    encoding="utf-8"
) as f:

    f.write(
        f"Version created: {timestamp}\n"
    )

    f.write(
        f"Saved in: {version_folder}\n"
    )

    f.write(
        "-" * 50 + "\n"
    )


print("\nVersion history updated:")
print(log_file)


# ==========================================
# DONE
# ==========================================

print("\n===================================")
print("MODEL VERSIONING COMPLETED SUCCESSFULLY")
print("===================================\n")