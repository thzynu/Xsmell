import requests


# ==========================================
# START
# ==========================================

print("\n===================================")
print("XSMELL API UNIT TEST STARTED")
print("===================================\n")


# ==========================================
# API URL
# ==========================================

BASE_URL = "http://127.0.0.1:8000"


# ==========================================
# TEST HOME ROUTE
# ==========================================

def test_home():
    print("Testing GET / ...")

    try:
        response = requests.get(
            f"{BASE_URL}/"
        )

        print("Status Code:", response.status_code)
        print("Response:", response.json())
        print("GET / test passed\n")

    except Exception as e:
        print("GET / test failed")
        print("Error:", str(e))
        print()


# ==========================================
# TEST PREDICT ROUTE
# ==========================================

def test_predict():
    print("Testing POST /predict ...")

    sample_data = {
        "lines_of_code": 450,
        "cyclomatic_complexity": 18,
        "num_methods": 12,
        "num_classes": 3,
        "pre_refactor_complexity": 25,
        "post_refactor_complexity": 15,
        "technical_debt_minutes": 120,
        "maintainability_index": 72,
        "bug_prone_score": 0.68,
        "developer_experience_years": 4
    }

    try:
        response = requests.post(
            f"{BASE_URL}/predict",
            json=sample_data
        )

        print("Status Code:", response.status_code)
        print("Response:", response.json())
        print("POST /predict test passed\n")

    except Exception as e:
        print("POST /predict test failed")
        print("Error:", str(e))
        print()


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    test_home()

    test_predict()

    print("===================================")
    print("UNIT TEST COMPLETED")
    print("===================================\n")