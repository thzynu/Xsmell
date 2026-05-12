import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import joblib

# ── Đường dẫn ────────────────────────────────────────────────────────────────
MODEL_PATH  = r"models\xgboost_model.pkl"
SCALER_PATH = r"models\scaler.pkl"
DATA_PATH   = r"dataset\code_smells_refactoring_dataset_120k.csv"

FEATURE_COLS = [
    "lines_of_code",
    "cyclomatic_complexity",
    "num_methods",
    "num_classes",
    "pre_refactor_complexity",
    "post_refactor_complexity",
    "technical_debt_minutes",
    "maintainability_index",
    "bug_prone_score",
    "developer_experience_years",
]

FEATURE_LABELS = {
    "lines_of_code":              "Lines of Code (LOC)",
    "cyclomatic_complexity":      "Cyclomatic Complexity (CC)",
    "num_methods":                "Number of Methods (NOM)",
    "num_classes":                "Number of Classes",
    "pre_refactor_complexity":    "Pre-Refactor Complexity",
    "post_refactor_complexity":   "Post-Refactor Complexity",
    "technical_debt_minutes":     "Technical Debt (min)",
    "maintainability_index":      "Maintainability Index (MI)",
    "bug_prone_score":            "Bug-Prone Score",
    "developer_experience_years": "Developer Experience (yrs)",
}

SAMPLE = 2000
DPI    = 180

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading model...")
model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("Loading data...")
df = pd.read_csv(DATA_PATH)
available = [c for c in FEATURE_COLS if c in df.columns]
X_raw = df[available].dropna().reset_index(drop=True)

X_scaled = pd.DataFrame(
    scaler.transform(X_raw),
    columns=[FEATURE_LABELS.get(c, c) for c in available]
)

np.random.seed(42)
idx_sample = np.random.choice(len(X_scaled), size=min(SAMPLE, len(X_scaled)), replace=False)
X_sample = X_scaled.iloc[idx_sample].reset_index(drop=True)

# ── SHAP ──────────────────────────────────────────────────────────────────────
print("Computing SHAP values (1-3 min)...")
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)   # list nếu multiclass

# Chuẩn hoá về 2D: (n_samples, n_features)
if isinstance(shap_values, list):
    shap_2d = np.mean(np.abs(np.stack(shap_values, axis=0)), axis=0)
    class_totals = [np.abs(sv).sum() for sv in shap_values]
    best_class   = int(np.argmax(class_totals))
    shap_single  = shap_values[best_class]
    ev = explainer.expected_value
    base_single = float(ev[best_class]) if hasattr(ev, '__len__') else float(ev)
else:
    # shap_values là numpy array — có thể shape (n,f) hoặc (n,f,c)
    sv = np.array(shap_values)
    if sv.ndim == 3:
        # (n_samples, n_features, n_classes)
        class_totals = np.abs(sv).sum(axis=(0,1))
        best_class   = int(np.argmax(class_totals))
        shap_single  = sv[:, :, best_class]
        shap_2d      = np.mean(np.abs(sv), axis=2)
    else:
        best_class  = 0
        shap_single = sv
        shap_2d     = sv
    ev = explainer.expected_value
    base_single = float(ev[best_class]) if hasattr(ev, '__len__') else float(ev)

print("SHAP computed. Generating figures...")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE Beeswarm Plot
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 5.5))
shap.summary_plot(
    shap_single,
    X_sample,
    plot_type="dot",
    show=False,
    max_display=10,
    plot_size=None,
)
plt.title(
    "SHAP Beeswarm Plot — Feature Impact on Code Smell Prediction\n"
    "(XSmell XGBoost Classifier, n=2,000 instances)",
    fontsize=11, pad=10
)
plt.xlabel("SHAP value (impact on model output)", fontsize=10)
plt.tight_layout()
plt.savefig("figure_shap_beeswarm.png", dpi=DPI, bbox_inches="tight")
plt.close()
print("  ✓ figure_shap_beeswarm.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE Bar Plot (Global Feature Importance)
# ═══════════════════════════════════════════════════════════════════════════════
mean_shap = pd.Series(
    np.mean(np.abs(shap_single), axis=0),
    index=X_sample.columns
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(mean_shap.index, mean_shap.values, color="#4C72B0", edgecolor="white")
ax.set_xlabel("mean(|SHAP value|)  (average impact on model output)", fontsize=10)
ax.set_title(
    "SHAP Global Feature Importance — Mean |SHAP| per Feature\n"
    "(XSmell XGBoost Classifier, n=2,000 instances)",
    fontsize=11, pad=10
)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("figure_shap_bar.png", dpi=DPI, bbox_inches="tight")
plt.close()
print("  ✓ figure_shap_bar.png")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE Waterfall Plot (Local Explanation)
# ═══════════════════════════════════════════════════════════════════════════════
row_mag    = np.abs(shap_single).sum(axis=1)
idx_smelly = int(np.argmax(row_mag))
idx_clean  = int(np.argmin(row_mag))

def make_exp(idx):
    return shap.Explanation(
        values        = shap_single[idx],
        base_values   = base_single,
        data          = X_sample.iloc[idx].values,
        feature_names = list(X_sample.columns),
    )

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

plt.sca(axes[0])
shap.plots.waterfall(make_exp(idx_smelly), max_display=8, show=False)
axes[0].set_title(
    "(A) High-Severity Smell Instance\n(e.g., God Class candidate)",
    fontsize=10, pad=8
)

plt.sca(axes[1])
shap.plots.waterfall(make_exp(idx_clean), max_display=8, show=False)
axes[1].set_title(
    "(B) Clean / Low-Severity Instance\n(e.g., well-structured class)",
    fontsize=10, pad=8
)

fig.suptitle(
    "Figure SHAP Waterfall Plot — Local Per-Instance Explanation\n"
    "(XSmell XGBoost Classifier)",
    fontsize=12, y=1.02
)
plt.tight_layout()
plt.savefig("figure_shap_waterfall.png", dpi=DPI, bbox_inches="tight")
plt.close()
print("  ✓ figure_shap_waterfall.png")

print("\nDone! 3 PNG files saved in current directory.")
print("Caption source: (Source: Author's own computation using XSmell XGBoost model and SHAP library v0.44.1)")