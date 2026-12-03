import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRanker


# ============================================================
# BSPAI STAGE 13
# XGBOOST MODEL INFERENCE ENGINE
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

STAGE9_DIR = ROOT / "results" / "ml_pipeline" / "stage9"
OUTPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage13"

MODEL_FILE = STAGE9_DIR / "xgboost_pairwise_model.json"
TRAINING_FILE = STAGE9_DIR / "training_data.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


IDENTIFIER_COLUMNS = {
    "cancer",
    "cancer_context",
    "cancer_type",
    "query_id",
    "group_id",
    "ranking_group",
    "pair_id",
    "target_pair",
    "candidate_pair",
    "pair",
    "gene_a",
    "gene_b",
    "gene1",
    "gene2",
    "target_a",
    "target_b",
    "relevance",
    "label",
    "target",
    "rank",
    "xgboost_score",
    "prediction",
    "predicted_score",
}


def find_column(df, candidates):
    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)


def load_model():
    print("\n1. Loading trained XGBoost model...")

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_FILE}"
        )

    model = XGBRanker()
    model.load_model(str(MODEL_FILE))

    print("XGBoost model loaded successfully.")

    return model


def recover_feature_schema(model, training_data):
    print("\n2. Recovering exact model feature schema...")

    booster = model.get_booster()
    model_features = booster.feature_names

    if model_features:
        features = list(model_features)
        schema_source = "XGBoost saved model feature names"

    else:
        importance_file = STAGE9_DIR / "feature_importance.csv"

        if importance_file.exists():
            importance = pd.read_csv(importance_file)

            feature_column = find_column(
                importance,
                ["feature", "feature_name"]
            )

            if feature_column is not None:
                features = (
                    importance[feature_column]
                    .dropna()
                    .astype(str)
                    .tolist()
                )
                schema_source = "Stage 9 feature importance"

            else:
                features = []

        else:
            features = []

        if not features:
            raise ValueError(
                "The saved model does not expose feature names, "
                "and feature_importance.csv cannot provide them. "
                "Inference stopped to prevent incorrect feature order."
            )

    if len(features) != len(set(features)):
        raise ValueError("Duplicate model feature names detected.")

    missing = [
        feature for feature in features
        if feature not in training_data.columns
    ]

    if missing:
        raise ValueError(
            f"Model features missing from training_data.csv: {missing}"
        )

    print(f"Feature schema source: {schema_source}")
    print(f"Exact model features recovered: {len(features)}")

    for number, feature in enumerate(features, start=1):
        print(f"{number:02d}. {feature}")

    return features, schema_source


def identify_metadata_columns(df):
    cancer_col = find_column(
        df,
        [
            "cancer",
            "cancer_context",
            "cancer_type",
            "query_id",
            "group_id",
            "ranking_group",
        ]
    )

    pair_col = find_column(
        df,
        [
            "pair_id",
            "target_pair",
            "candidate_pair",
            "pair",
        ]
    )

    if pair_col is None:
        gene_a = find_column(
            df,
            ["gene_a", "gene1", "target_a", "target_1"]
        )

        gene_b = find_column(
            df,
            ["gene_b", "gene2", "target_b", "target_2"]
        )

        if gene_a and gene_b:
            first = df[gene_a].astype(str).str.strip()
            second = df[gene_b].astype(str).str.strip()

            df["_inference_pair_id"] = [
                "__".join(sorted([a, b]))
                for a, b in zip(first, second)
            ]

            pair_col = "_inference_pair_id"

    return df, cancer_col, pair_col


def prepare_features(df, feature_names):
    print("\n3. Preparing inference features...")

    missing_features = [
        feature for feature in feature_names
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            "Input data is missing required model features: "
            + ", ".join(missing_features)
        )

    X = df[feature_names].copy()

    for feature in feature_names:
        X[feature] = pd.to_numeric(
            X[feature],
            errors="coerce"
        )

    X = X.replace([np.inf, -np.inf], np.nan)

    all_missing = [
        feature for feature in feature_names
        if X[feature].isna().all()
    ]

    if all_missing:
        raise ValueError(
            "Entire model features are missing or non-numeric: "
            + ", ".join(all_missing)
        )

    print(f"Input records: {len(X)}")
    print(f"Features supplied: {len(feature_names)}")
    print(f"Missing feature values: {int(X.isna().sum().sum())}")

    # XGBoost handles missing feature values natively.
    # No new imputation or feature transformation is introduced.

    return X


def generate_predictions(model, X):
    print("\n4. Running XGBoost inference...")

    scores = model.predict(X)

    if len(scores) != len(X):
        raise RuntimeError(
            "Prediction count does not match input record count."
        )

    if not np.isfinite(scores).all():
        raise ValueError(
            "Model generated invalid or non-finite prediction scores."
        )

    print("XGBoost inference completed.")
    print(f"Predictions generated: {len(scores)}")

    return scores


def rank_predictions(df, cancer_col, score_col):
    print("\n5. Creating cancer-specific rankings...")

    if cancer_col:
        df["_inference_group"] = (
            df[cancer_col].astype(str)
        )
    else:
        raise ValueError(
            "Cancer or ranking-group metadata is required "
            "to generate cancer-specific rankings."
        )

    df = df.sort_values(
        ["_inference_group", score_col],
        ascending=[True, False],
        kind="mergesort"
    ).copy()

    df["xgboost_rank"] = (
        df.groupby("_inference_group")[score_col]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    df["ranking_algorithm"] = (
        "XGBoost XGBRanker rank:pairwise"
    )

    df["interpretation"] = (
        "Relative model ranking score; not a probability "
        "of clinical efficacy or safety."
    )

    return df.sort_values(
        ["_inference_group", "xgboost_rank"]
    )


def create_outputs(df, feature_names, schema_source, input_file):
    print("\n6. Saving inference outputs...")

    combined_file = (
        OUTPUT_DIR / "stage13_inference_rankings.csv"
    )

    df.to_csv(combined_file, index=False)

    group_col = "_inference_group"

    summaries = []

    for cancer, group in df.groupby(group_col):
        group = group.sort_values("xgboost_rank")

        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "_",
            str(cancer).lower()
        )

        output_file = (
            OUTPUT_DIR
            / f"{safe_name}_inference_rankings.csv"
        )

        group.to_csv(output_file, index=False)

        first = group.iloc[0]

        pair_col = find_column(
            group,
            [
                "pair_id",
                "target_pair",
                "candidate_pair",
                "pair",
                "_inference_pair_id",
            ]
        )

        summaries.append({
            "cancer": str(cancer),
            "candidate_pairs": int(len(group)),
            "top_pair": (
                str(first[pair_col])
                if pair_col else "identifier unavailable"
            ),
            "top_xgboost_score": float(
                first["xgboost_score"]
            ),
        })

        print(
            f"{cancer}: {len(group)} pairs; "
            f"top pair={summaries[-1]['top_pair']}"
        )

    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "inference_summary.csv",
        index=False
    )

    report = {
        "stage": 13,
        "stage_name": "XGBoost Model Inference Engine",
        "status": "completed",
        "model": str(MODEL_FILE),
        "model_algorithm": "XGBoost XGBRanker",
        "objective": "rank:pairwise",
        "input_file": str(input_file),
        "prediction_records": int(len(df)),
        "cancer_groups": int(df[group_col].nunique()),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "feature_schema_source": schema_source,
        "ranking_method": "XGBoost prediction scores",
        "clinical_probability_generated": False,
        "independent_validation_performed": False,
        "outputs": [
            "stage13_inference_rankings.csv",
            "inference_summary.csv",
        ],
        "output_directory": str(OUTPUT_DIR),
    }

    save_json(
        report,
        OUTPUT_DIR / "stage13_inference_report.json"
    )

    print("Inference outputs saved successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="BSPAI XGBoost inference engine"
    )

    parser.add_argument(
        "--input",
        type=str,
        default=str(TRAINING_FILE),
        help="CSV containing candidate pair features."
    )

    args = parser.parse_args()

    input_file = Path(args.input)

    print("=" * 68)
    print("BSPAI PHASE 13 - XGBOOST INFERENCE ENGINE")
    print("=" * 68)

    print("\n0. Checking input files...")

    if not input_file.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_file}"
        )

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"XGBoost model not found: {MODEL_FILE}"
        )

    if not TRAINING_FILE.exists():
        raise FileNotFoundError(
            f"Training reference file not found: {TRAINING_FILE}"
        )

    input_data = pd.read_csv(input_file)
    training_data = pd.read_csv(TRAINING_FILE)

    if input_data.empty or training_data.empty:
        raise ValueError(
            "Input data or training reference data is empty."
        )

    print(f"Input records: {len(input_data)}")

    model = load_model()

    feature_names, schema_source = recover_feature_schema(
        model,
        training_data
    )

    input_data, cancer_col, pair_col = (
        identify_metadata_columns(input_data)
    )

    if cancer_col is None:
        raise ValueError(
            "Cancer/group column not found in input data."
        )

    if pair_col is None:
        raise ValueError(
            "Pair identifier or two target-gene columns "
            "not found in input data."
        )

    if input_data.duplicated(
        subset=[cancer_col, pair_col]
    ).any():
        raise ValueError(
            "Duplicate cancer-specific target pairs found."
        )

    X = prepare_features(
        input_data,
        feature_names
    )

    scores = generate_predictions(
        model,
        X
    )

    input_data["xgboost_score"] = scores

    ranked = rank_predictions(
        input_data,
        cancer_col,
        "xgboost_score"
    )

    create_outputs(
        ranked,
        feature_names,
        schema_source,
        input_file
    )

    print("\nPHASE 13 COMPLETED SUCCESSFULLY")
    print("=" * 68)
    print(f"Records processed: {len(ranked)}")
    print(f"Features used: {len(feature_names)}")
    print(f"Cancer groups: {ranked['_inference_group'].nunique()}")
    print("Algorithm: XGBoost XGBRanker")
    print("Objective: rank:pairwise")
    print("New model training: NOT PERFORMED")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nPHASE 13 FAILED")
        print(f"Reason: {error}")
        sys.exit(1)
