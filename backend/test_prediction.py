import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
import pandas as pd

from backend.app.services.model_service import model_service
ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "results"
    / "ml_pipeline"
    / "stage13"
    / "stage13_inference_rankings.csv"
)

OUTPUT_FILE = (
    ROOT
    / "results"
    / "ml_pipeline"
    / "stage14"
    / "api_prediction_test.json"
)


def main():

    print("=" * 60)
    print("BSPAI PHASE 14 - REAL MODEL PREDICTION TEST")
    print("=" * 60)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Stage 13 input not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    required = ["_inference_group"]

    for column in required:
        if column not in data.columns:
            raise ValueError(
                f"Required column missing: {column}"
            )

    if "pair_id" not in data.columns:
        raise ValueError(
            "pair_id not found in Stage 13 data."
        )

    records = []

    for _, row in data.iterrows():

        record = {
            "cancer": str(row["_inference_group"]),
            "pair_id": str(row["pair_id"]),
        }

        for feature in model_service.feature_names:
            record[feature] = row[feature]

        records.append(record)

    predictions = model_service.predict(records)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            predictions,
            file,
            indent=4,
            default=str
        )

    print("\nPREDICTION TEST SUCCESSFUL")

    print(f"Input records: {len(data)}")
    print(f"Predictions: {len(predictions)}")
    print(
        "Cancer groups:",
        sorted(data["_inference_group"].astype(str).unique())
    )

    print("\nTOP 3 PAIRS PER CANCER")

    results = pd.DataFrame(predictions)

    for cancer, group in results.groupby("cancer"):

        print(f"\n{cancer}")

        top = group.sort_values(
            "xgboost_rank"
        ).head(3)

        for _, row in top.iterrows():
            print(
                f"Rank {row['xgboost_rank']}: "
                f"{row['pair_id']} "
                f"(score={row['xgboost_score']:.6f})"
            )

    print("\nOutput saved to:")
    print(OUTPUT_FILE)

    print("=" * 60)


if __name__ == "__main__":
    main()