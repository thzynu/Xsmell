# export_report.py

import pandas as pd
from datetime import datetime
import os


# ==========================================
# START
# ==========================================

print("\n===================================")
print("XSMELL EXPORT REPORT STARTED")
print("===================================\n")


# ==========================================
# CREATE RESULTS FOLDER
# ==========================================

os.makedirs("results", exist_ok=True)


# ==========================================
# LOAD PREDICTION RESULTS
# ==========================================

print("Loading prediction results...")

INPUT_FILE = "results/prediction_results.csv"

if not os.path.exists(INPUT_FILE):
    print("ERROR: prediction_results.csv not found!")
    exit()

df = pd.read_csv(INPUT_FILE)

print("Prediction results loaded successfully.")
print("Total records:", len(df))


# ==========================================
# SUMMARY STATISTICS
# ==========================================

print("\nGenerating summary statistics...")

total_records = len(df)

smell_distribution = (
    df["predicted_smell_type"]
    .value_counts()
    .reset_index()
)

smell_distribution.columns = [
    "Code Smell Type",
    "Count"
]

severity_distribution = (
    df["predicted_severity"]
    .value_counts()
    .reset_index()
)

severity_distribution.columns = [
    "Severity Level",
    "Count"
]


# ==========================================
# EXPORT EXCEL REPORT
# ==========================================

print("\nExporting Excel report...")

excel_path = "results/final_report.xlsx"

with pd.ExcelWriter(excel_path) as writer:

    df.to_excel(
        writer,
        sheet_name="Prediction Results",
        index=False
    )

    smell_distribution.to_excel(
        writer,
        sheet_name="Smell Distribution",
        index=False
    )

    severity_distribution.to_excel(
        writer,
        sheet_name="Severity Distribution",
        index=False
    )

print(f"Saved: {excel_path}")


# ==========================================
# EXPORT TXT REPORT
# ==========================================

print("\nExporting TXT report...")

txt_path = "results/final_report.txt"

with open(
    txt_path,
    "w",
    encoding="utf-8"
) as f:

    f.write("===================================\n")
    f.write("XSMELL FINAL REPORT\n")
    f.write("===================================\n\n")

    f.write(
        f"Generated at: {datetime.now()}\n\n"
    )

    f.write(
        f"Total Prediction Records: {total_records}\n\n"
    )

    f.write("SMELL TYPE DISTRIBUTION\n")
    f.write("-----------------------------------\n")

    for _, row in smell_distribution.iterrows():
        f.write(
            f"{row['Code Smell Type']}: {row['Count']}\n"
        )

    f.write("\nSEVERITY DISTRIBUTION\n")
    f.write("-----------------------------------\n")

    for _, row in severity_distribution.iterrows():
        f.write(
            f"{row['Severity Level']}: {row['Count']}\n"
        )

print(f"Saved: {txt_path}")


# ==========================================
# DONE
# ==========================================

print("\n===================================")
print("EXPORT REPORT COMPLETED SUCCESSFULLY")
print("===================================\n")