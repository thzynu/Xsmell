import os
import pandas as pd
from datetime import datetime


# ==========================================
# CONFIG
# ==========================================

INPUT_FILE = "results/prediction_results.csv"
OUTPUT_FILE = "results/final_report.txt"


# ==========================================
# CREATE RESULTS FOLDER
# ==========================================

os.makedirs("results", exist_ok=True)


# ==========================================
# CHECK FILE EXISTS
# ==========================================

print("\n===================================")
print("XSMELL REPORT GENERATOR STARTED")
print("===================================\n")

if not os.path.exists(INPUT_FILE):
    print(f"File not found: {INPUT_FILE}")
    print("Please run batch_predict.py first.")
    exit()


# ==========================================
# LOAD PREDICTION RESULTS
# ==========================================

print("Loading prediction results...")

df = pd.read_csv(INPUT_FILE)

print("Prediction results loaded successfully.")
print(f"Total records: {len(df)}")


# ==========================================
# BASIC STATISTICS
# ==========================================

print("\nGenerating report statistics...")

total_files = len(df)

smell_type_counts = df["predicted_smell_type"].value_counts()

severity_counts = df["predicted_severity"].value_counts()

most_common_smell = smell_type_counts.idxmax()
most_common_smell_count = smell_type_counts.max()

most_common_severity = severity_counts.idxmax()
most_common_severity_count = severity_counts.max()


# ==========================================
# WRITE REPORT
# ==========================================

print("Writing final report...")

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    file.write("=====================================\n")
    file.write("XSMELL FINAL PREDICTION REPORT\n")
    file.write("=====================================\n\n")

    file.write(
        f"Generated Time: "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    )

    file.write("========== OVERVIEW ==========\n\n")

    file.write(f"Total analyzed files: {total_files}\n\n")

    file.write(
        f"Most common code smell type: "
        f"{most_common_smell} "
        f"({most_common_smell_count} files)\n"
    )

    file.write(
        f"Most common severity level: "
        f"{most_common_severity} "
        f"({most_common_severity_count} files)\n\n"
    )

    file.write("========== CODE SMELL TYPE DISTRIBUTION ==========\n\n")

    for smell, count in smell_type_counts.items():
        percentage = round((count / total_files) * 100, 2)

        file.write(
            f"{smell}: {count} files "
            f"({percentage}%)\n"
        )

    file.write("\n")

    file.write("========== SEVERITY DISTRIBUTION ==========\n\n")

    for severity, count in severity_counts.items():
        percentage = round((count / total_files) * 100, 2)

        file.write(
            f"{severity}: {count} files "
            f"({percentage}%)\n"
        )

    file.write("\n")

    file.write("========== DETAILED SAMPLE RESULTS ==========\n\n")

    sample_rows = df.head(20)

    for index, row in sample_rows.iterrows():

        file.write(
            f"File #{index + 1}\n"
        )

        file.write(
            f"Predicted Smell Type: "
            f"{row['predicted_smell_type']}\n"
        )

        file.write(
            f"Predicted Severity: "
            f"{row['predicted_severity']}\n"
        )

        file.write("-" * 40 + "\n")

    file.write("\n")
    file.write("========== END OF REPORT ==========\n")


# ==========================================
# DONE
# ==========================================

print("\n===================================")
print("REPORT GENERATED SUCCESSFULLY")
print("===================================")

print(f"\nSaved to: {OUTPUT_FILE}\n")