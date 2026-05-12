import os
import joblib
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score

import xgboost as xgb


# ==========================================
# CONFIG
# ==========================================

DATA_PATH = "dataset/code_smells_refactoring_dataset_120k.csv"

MODEL_PATH = "models/xgboost_model.pkl"
SCALER_PATH = "models/scaler.pkl"
ENCODER_PATH = "models/encoders.pkl"

TARGET_COLUMN = "smell_severity"


# ==========================================
# CREATE FOLDERS
# ==========================================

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
# REMOVE DATA LEAKAGE COLUMNS
# ==========================================

print("\nDropping unnecessary columns...")

DROP_COLUMNS = [

    "project_id",
    "file_name",
    "language",
    "framework",

    "refactoring_applied",
    "code_smell_type",
    "refactoring_suggested"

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

target_encoder = LabelEncoder()

y = target_encoder.fit_transform(y)

encoders = {}

encoders["target"] = target_encoder

joblib.dump(encoders, ENCODER_PATH)

print("Target encoding completed.")


# ==========================================
# TRAIN TEST SPLIT
# ==========================================

print("\nSplitting dataset (train/test)...")

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.15,

    stratify=y,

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

print("\nTraining XGBoost model...")

model = xgb.XGBClassifier(

    objective="multi:softprob",

    eval_metric="mlogloss",

    n_estimators=400,

    max_depth=10,

    learning_rate=0.05,

    subsample=0.8,

    colsample_bytree=0.8,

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

macro_f1 = f1_score(

    y_test,
    y_pred,

    average="macro"

)

print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print("Accuracy:", accuracy)

print("Macro F1-score:", macro_f1)


print("\nClassification Report:\n")

print(

    classification_report(

        y_test,
        y_pred

    )

)


# ==========================================
# CONFUSION MATRIX
# ==========================================

print("Saving confusion matrix...")

cm = confusion_matrix(

    y_test,
    y_pred

)

plt.figure(figsize=(10, 8))

sns.heatmap(

    cm,

    annot=False,

    cmap="Blues"

)

plt.title("Confusion Matrix")

plt.savefig(

    "images/confusion_matrix.png"

)

plt.close()

print("Confusion matrix saved.")


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

print("Saving feature importance chart...")

xgb.plot_importance(

    model,

    max_num_features=15

)

plt.title("Top Feature Importance")

plt.savefig(

    "images/feature_importance.png"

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

print("Model saved successfully.")


# ==========================================
# DONE
# ==========================================

print("\nTraining pipeline completed successfully!")