# ==========================================
# XSMELL MAIN CONTROLLER
# Central Execution File for Whole System
# Author: Tran Thanh Vy
# ==========================================

import os
import sys


# ==========================================
# SYSTEM HEADER
# ==========================================

def show_header():

    print("\n==========================================")
    print("        XSMELL AI MAIN SYSTEM")
    print(" Code Smell Detection & Refactoring Tool")
    print("==========================================\n")


# ==========================================
# MAIN MENU
# ==========================================

def show_menu():

    print("Select an option:\n")

    print("1. Train Smell Severity Model")
    print("2. Train Code Smell Type Model")
    print("3. Train Regression Model")

    print("4. Predict Single Input")
    print("5. Batch Prediction from CSV")

    print("6. Evaluate All Models")
    print("7. Generate Final Report")

    print("8. Launch Streamlit Web App")

    print("9. Exit\n")


# ==========================================
# EXECUTE FILE
# ==========================================

def run_python_file(filename):

    print(f"\nRunning: {filename}\n")

    if not os.path.exists(filename):
        print(f"File not found: {filename}")
        return

    os.system(f"python {filename}")


# ==========================================
# LAUNCH STREAMLIT
# ==========================================

def launch_streamlit():

    print("\nLaunching Streamlit App...\n")

    if not os.path.exists("app.py"):
        print("app.py not found.")
        return

    os.system("streamlit run app.py")


# ==========================================
# MAIN LOOP
# ==========================================

def main():

    while True:

        show_header()
        show_menu()

        choice = input("Enter your choice (1-9): ")

        if choice == "1":
            run_python_file("train_model.py")

        elif choice == "2":
            run_python_file("train_smell_type_model.py")

        elif choice == "3":
            run_python_file("train_regression_model.py")

        elif choice == "4":
            run_python_file("predict_pipeline.py")

        elif choice == "5":
            run_python_file("batch_predict.py")

        elif choice == "6":
            run_python_file("evaluation_metrics.py")

        elif choice == "7":
            run_python_file("report_generator.py")

        elif choice == "8":
            launch_streamlit()

        elif choice == "9":
            print("\nExiting XSMELL System...")
            print("Goodbye!\n")
            sys.exit()

        else:
            print("\nInvalid choice. Please try again.\n")

        input("\nPress Enter to continue...")


# ==========================================
# RUN PROGRAM
# ==========================================

if __name__ == "__main__":
    main()