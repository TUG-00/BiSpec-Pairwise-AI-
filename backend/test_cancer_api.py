import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

passed = 0
failed = 0


def check(name, response, expected=200):
    global passed, failed

    if response.status_code == expected:
        print(f"PASS: {name} - HTTP {response.status_code}")
        passed += 1
    else:
        print(f"FAIL: {name} - HTTP {response.status_code}")
        print(response.text[:1000])
        failed += 1


print("\n========== BSPAI CANCER API TESTING ==========\n")

# 1. List all cancers
response = client.get("/api/v1/cancers")
check("List all cancers", response)

if response.status_code == 200:

    cancer_items = response.json().get("cancers", [])

    print("\nAvailable cancers:")

    for item in cancer_items:
        print(item)

    for item in cancer_items:

        cancer = item["cancer"]

        print(f"\n========== {cancer.upper()} ==========\n")

        # 2. Cancer summary
        summary = client.get(
            f"/api/v1/cancers/{cancer}/summary"
        )
        check(f"{cancer} summary", summary)

        # 3. All candidate pairs
        pairs_response = client.get(
            f"/api/v1/cancers/{cancer}/pairs"
        )
        check(f"{cancer} all pairs", pairs_response)

        pair_id = None

        if pairs_response.status_code == 200:
            pairs = pairs_response.json().get("pairs", [])

            print("Total candidate pairs:", len(pairs))

            if pairs:
                pair_id = pairs[0].get("pair_id")

        # 4. Top 20 pairs
        top20 = client.get(
            f"/api/v1/cancers/{cancer}/top20"
        )
        check(f"{cancer} top 20", top20)

        if top20.status_code == 200:
            print(
                "Returned top pairs:",
                top20.json().get("total_pairs")
            )

        # 5. Individual pair details
        if pair_id:
            details = client.get(
                f"/api/v1/cancers/{cancer}/pairs/{pair_id}"
            )
            check(f"{cancer} pair details", details)
        else:
            print(f"SKIP: No pair ID available for {cancer}")


# 6. Invalid cancer test
invalid = client.get(
    "/api/v1/cancers/invalid_cancer/summary"
)
check("Invalid cancer handling", invalid, 404)


print("\n========== FINAL TEST SUMMARY ==========")
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nALL CANCER API TESTS PASSED.")
else:
    print("\nSOME TESTS FAILED. REVIEW THE ERRORS ABOVE.")