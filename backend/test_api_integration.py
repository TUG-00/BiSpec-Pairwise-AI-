import sys
from pathlib import Path

# Ensure the project root is available for imports
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app


client = TestClient(app)

passed = 0
failed = 0


def check(name, method, url, payload=None):
    global passed, failed

    try:
        if method == "GET":
            response = client.get(url)
        else:
            response = client.post(url, json=payload)

        if response.status_code == 200:
            print(f"PASS: {name} - HTTP {response.status_code}")
            passed += 1
        else:
            print(f"FAIL: {name} - HTTP {response.status_code}")
            print(response.text[:1000])
            failed += 1

        return response

    except Exception as error:
        print(f"FAIL: {name} - {error}")
        failed += 1
        return None


print("\n========== BSPAI FASTAPI INTEGRATION TEST ==========\n")

check("Application root", "GET", "/")
check("Swagger documentation", "GET", "/openapi.json")

check("All targets", "GET", "/api/v1/targets")
check("Breast targets", "GET", "/api/v1/targets?cancer=breast")
check("Liver targets", "GET", "/api/v1/targets?cancer=liver")
check("Colorectal targets", "GET", "/api/v1/targets?cancer=colorectal")

check(
    "Pair comparison",
    "POST",
    "/api/v1/compare",
    {
        "cancer": "breast",
        "target_1": "CD276",
        "target_2": "EPCAM"
    }
)

check(
    "Breast evidence",
    "GET",
    "/api/v1/evidence/breast/CD276/EPCAM"
)

check(
    "Liver evidence",
    "GET",
    "/api/v1/evidence/liver/ERBB3/GPC3"
)

check(
    "Colorectal evidence",
    "GET",
    "/api/v1/evidence/colorectal/CD276/CEACAM6"
)

print("\n========== PREDICTION ROUTES ==========")

for route in app.routes:
    path = getattr(route, "path", "")
    methods = getattr(route, "methods", set())

    if "predict" in path.lower():
        print(path, sorted(methods))

print("\n========== FINAL SUMMARY ==========")
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("All included integration tests passed.")
else:
    print("Some tests failed. Check the errors above.")