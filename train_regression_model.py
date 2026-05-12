import os
import joblib
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

import xgboost as xgb


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = "dataset/code_smells_refactoring_dataset_120k.csv"

MODEL_PATH = "models/xgb_regressor.pkl"

SCALER_PATH = "models/scaler_regression.pkl"

TARGET_COLUMN = "post_refactor_complexity"


# ==========================================
# CREATE OUTPUT FOLDERS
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
# DROP NON-NUMERIC / LEAKAGE COLUMNS
# ==========================================

print("\nDropping unnecessary columns...")

DROP_COLUMNS = [

    "project_id",
    "file_name",
    "language",
    "framework",

    "code_smell_type",
    "refactoring_suggested",
    "refactoring_applied",

    "bug_prone_score",
    "technical_debt_minutes",
    "smell_severity"

]

existing_cols = [c for c in DROP_COLUMNS if c in df.columns]

df = df.drop(columns=existing_cols)

print("Remaining columns:")

print(df.columns)


# ==========================================
# CORRELATION HEATMAP (SAVE IMAGE)
# ==========================================

print("\nSaving correlation heatmap...")

plt.figure(figsize=(10,8))

sns.heatmap(

    df.corr(),

    annot=True,

    cmap="coolwarm"

)

plt.title("Feature Correlation Matrix")

plt.savefig("images/correlation_matrix.png")

plt.close()

print("Correlation heatmap saved.")


# ==========================================
# SPLIT FEATURES / TARGET
# ==========================================

print("\nSplitting features and target...")

X = df.drop(columns=[TARGET_COLUMN])

y = df[TARGET_COLUMN]

print("Feature shape:", X.shape)

print("Label shape:", y.shape)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

print("\nSplitting dataset (train/test)...")

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.15,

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

joblib.dump(

    scaler,
    SCALER_PATH

)

print("Scaler saved.")


# ==========================================
# TRAIN XGBOOST REGRESSOR
# ==========================================

print("\nTraining XGBoost Regressor...")

model = xgb.XGBRegressor(

    n_estimators=800,

    max_depth=8,

    learning_rate=0.03,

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

y_pred = model.predict(

    X_test_scaled

)


r2 = r2_score(

    y_test,
    y_pred

)

mae = mean_absolute_error(

    y_test,
    y_pred

)

rmse = np.sqrt(

    mean_squared_error(

        y_test,
        y_pred

    )

)


print("\n==============================")

print("MODEL PERFORMANCE")

print("==============================")

print("R² Score:", r2)

print("MAE:", mae)

print("RMSE:", rmse)


# ==========================================
# FEATURE IMPORTANCE PLOT
# ==========================================

print("\nSaving feature importance chart...")

xgb.plot_importance(

    model,
    max_num_features=10

)

plt.title("Feature Importance (Technical Debt Prediction)")

plt.savefig(

    "images/feature_importance_regression.png"

)

plt.close()

print("Feature importance saved.")


# ==========================================
# ACTUAL vs PREDICTED SCATTER PLOT
# ==========================================

print("\nSaving prediction scatter plot...")

plt.figure(figsize=(8,6))

plt.scatter(

    y_test,
    y_pred,

    alpha=0.3

)

plt.xlabel("Actual Technical Debt")

plt.ylabel("Predicted Technical Debt")

plt.title("Actual vs Predicted Technical Debt")

plt.savefig(

    "images/prediction_scatter_regression.png"

)

plt.close()

print("Scatter plot saved.")


# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(

    model,
    MODEL_PATH

)

print("\nModel saved successfully.")


# ==========================================
# DONE
# ==========================================

print("\nRegression pipeline completed successfully!")