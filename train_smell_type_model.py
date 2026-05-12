import os
import joblib
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

import xgboost as xgb


# ==========================================
# CONFIG
# ==========================================

DATA_PATH = "dataset/code_smells_refactoring_dataset_120k.csv"

TARGET_COLUMN = "code_smell_type"

MODEL_PATH = "models/xgb_smell_type_model.pkl"

SCALER_PATH = "models/scaler_smell_type.pkl"

ENCODER_PATH = "models/smell_type_encoder.pkl"


os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)


# ==========================================
# LOAD DATASET
# ==========================================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

print("\nColumns list:")

print(df.columns)


# ==========================================
# DROP NON-NUMERIC / UNUSED COLUMNS
# ==========================================

print("\nDropping unnecessary columns...")

DROP_COLUMNS = [

    "project_id",
    "file_name",
    "language",
    "framework",

    "refactoring_suggested",
    "refactoring_applied",

    "smell_severity"   # 🚨 fix lỗi string column

]

existing_cols = [c for c in DROP_COLUMNS if c in df.columns]

df = df.drop(columns=existing_cols)

print("Remaining columns:")

print(df.columns)


# ==========================================
# SPLIT FEATURES / TARGET
# ==========================================

print("\nSplitting features and target...")

X = df.drop(columns=[TARGET_COLUMN])

y = df[TARGET_COLUMN]

print("Feature shape:", X.shape)

print("Label shape:", y.shape)


# ==========================================
# ENCODE TARGET LABEL
# ==========================================

print("\nEncoding target label...")

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

joblib.dump(encoder, ENCODER_PATH)

print("Target encoding completed.")


# ==========================================
# TRAIN TEST SPLIT
# ==========================================

print("\nSplitting dataset (train/test)...")

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y_encoded,

    test_size=0.15,

    stratify=y_encoded,

    random_state=42

)

print("Train size:", X_train.shape)

print("Test size:", X_test.shape)


# ==========================================
# FEATURE SCALING
# ==========================================

print("\nScaling numeric features...")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, SCALER_PATH)

print("Scaler saved.")


# ==========================================
# TRAIN XGBOOST MODEL
# ==========================================

print("\nTraining XGBoost classifier...")

model = xgb.XGBClassifier(

    n_estimators=600,

    max_depth=8,

    learning_rate=0.05,

    subsample=0.9,

    colsample_bytree=0.9,

    random_state=42,

    tree_method="hist"

)

model.fit(

    X_train_scaled,
    y_train

)

print("Training finished.")


# ==========================================
# MODEL EVALUATION
# ==========================================

print("\nEvaluating model...")

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(

    y_test,
    y_pred

)


print("\n==============================")

print("MODEL PERFORMANCE")

print("==============================")

print("Accuracy:", accuracy)


print("\nClassification Report:\n")

print(classification_report(

    y_test,
    y_pred

))


# ==========================================
# CONFUSION MATRIX
# ==========================================

print("Saving confusion matrix...")

cm = confusion_matrix(

    y_test,
    y_pred

)

plt.figure(figsize=(8,6))

sns.heatmap(

    cm,

    annot=True,

    fmt="d"

)

plt.title("Confusion Matrix")

plt.savefig(

    "images/confusion_matrix_smell_type.png"

)

plt.close()

print("Confusion matrix saved.")


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

print("Saving feature importance chart...")

xgb.plot_importance(

    model,
    max_num_features=10

)

plt.title("Feature Importance")

plt.savefig(

    "images/feature_importance_smell_type.png"

)

plt.close()

print("Feature importance saved.")


# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(

    model,
    MODEL_PATH

)

print("\nModel saved successfully!")


# ==========================================
# DONE
# ==========================================

print("\nTraining pipeline completed successfully!")