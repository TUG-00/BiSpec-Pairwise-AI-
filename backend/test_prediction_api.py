import sys
import json
from pathlib import Path

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

payload = [
    {
        "cancer": "breast",
        "pair_id": "CD276__EPCAM",
        "features": {
            "pair_min_expression": 1.0,
            "pair_max_expression": 2.0,
            "pair_expression_difference": 1.0,
            "pair_expression_product": 2.0,
            "pair_mean_detection": 0.5,
            "pair_min_detection": 0.3,
            "pair_detection_difference": 0.2,
            "pair_single_positive_difference": 0.1,
            "string_score_available": 0.0,
            "pair_normal_max_expression": 1.0,
            "pair_normal_mean_expression": 0.5,
            "pair_normal_expression_difference": 0.5,
            "pair_normal_ihc_record_count": 0.0,
            "weak_preference_wins": 1.0,
            "weak_preference_losses": 0.0
        }
    }
]

response = client.post("/api/v1/predict", json=payload)

print("\n========== PREDICTION API TEST ==========")
print("HTTP STATUS:", response.status_code)
print("RESPONSE:")

try:
    print(json.dumps(response.json(), indent=4))
except Exception:
    print(response.text)

if response.status_code == 200:
    print("\nPASS: Prediction API returned successfully.")
else:
    print("\nFAIL: Prediction API test failed.")