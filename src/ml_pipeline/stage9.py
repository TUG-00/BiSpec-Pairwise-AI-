# ================================================================
# BSPAI STAGE 9 - XGBOOST PAIRWISE RANKING
# ================================================================

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRanker


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage8"
OUTPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage9"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_FILE = INPUT_DIR / "model_features.csv"
LABEL_FILE = INPUT_DIR / "relevance_labels.csv"
PREFERENCE_FILE = INPUT_DIR / "pairwise_preferences.csv"
AUDIT_FILE = INPUT_DIR / "feature_audit.csv"

KEYS = ["query_id", "pair_id"]

LABEL_CANDIDATES = [
    "relevance",
    "relevance_label",
    "relevance_grade",
    "relevance_score",
    "relevance_class",
    "label",
    "grade",
    "target",
]

WEAK_LABEL_FEATURES = {
    "pair_mean_expression",
    "pair_coexpression_mean",
    "pair_coexpression_product",
    "string_score",
    "string_score_normalized",
}


def log(message):
    print(message, flush=True)


def load_csv(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"{name} is empty.")

    log(f"{name}: {len(df)} records")
    return df


def validate_pair_table(df, name):
    missing = [c for c in KEYS if c not in df.columns]

    if missing:
        raise ValueError(
            f"{name} missing columns {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    for c in KEYS:
        df[c] = df[c].astype(str).str.strip()

        if df[c].eq("").any():
            raise ValueError(f"{name} contains empty {c} values.")

    return df


def identify_label_column(labels):
    for col in LABEL_CANDIDATES:
        if col in labels.columns:
            return col

    candidates = []

    for col in labels.columns:
        if col in KEYS:
            continue

        values = pd.to_numeric(labels[col], errors="coerce")

        if values.notna().all():
            candidates.append(col)

    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        "Cannot identify relevance-label column. "
        f"Available columns: {list(labels.columns)}"
    )


def validate_preferences(preferences):
    required = [
        "query_id",
        "preferred_pair",
        "less_preferred_pair",
    ]

    missing = [c for c in required if c not in preferences.columns]

    if missing:
        raise ValueError(
            f"Preference file missing {missing}. "
            f"Available columns: {list(preferences.columns)}"
        )

    for col in required:
        preferences[col] = preferences[col].astype(str).str.strip()

    return preferences


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def main():

    log("=" * 72)
    log("BSPAI STAGE 9 - XGBOOST PAIRWISE RANKING")
    log("=" * 72)

    # ------------------------------------------------------------
    # 1. LOAD INPUTS
    # ------------------------------------------------------------

    log("\n1. Loading Stage 8 datasets...")

    features = load_csv(FEATURE_FILE, "Feature records")
    labels = load_csv(LABEL_FILE, "Relevance records")
    preferences = load_csv(PREFERENCE_FILE, "Pairwise preferences")
    audit = load_csv(AUDIT_FILE, "Feature audit")

    # ------------------------------------------------------------
    # 2. VALIDATE INPUTS
    # ------------------------------------------------------------

    log("\n2. Validating input structures...")

    features = validate_pair_table(features, "Feature dataset")
    labels = validate_pair_table(labels, "Relevance dataset")
    preferences = validate_preferences(preferences)

    log("Feature structure: valid")
    log("Relevance structure: valid")
    log("Pairwise preference structure: valid")

    # ------------------------------------------------------------
    # 3. DUPLICATE CHECKS
    # ------------------------------------------------------------

    log("\n3. Checking duplicate records...")

    if features.duplicated(KEYS).any():
        raise ValueError("Duplicate feature query_id + pair_id records.")

    if labels.duplicated(KEYS).any():
        raise ValueError("Duplicate relevance query_id + pair_id records.")

    log("Feature duplicates: 0")
    log("Relevance duplicates: 0")

    # ------------------------------------------------------------
    # 4. IDENTIFY AUTHORITATIVE LABEL COLUMN
    # ------------------------------------------------------------

    log("\n4. Identifying relevance-label column...")

    label_column = identify_label_column(labels)
    log(f"Detected relevance column: {label_column}")

    label_table = labels[KEYS + [label_column]].copy()

    label_table = label_table.rename(
        columns={label_column: "relevance"}
    )

    label_table["relevance"] = pd.to_numeric(
        label_table["relevance"],
        errors="coerce"
    )

    if label_table["relevance"].isna().any():
        raise ValueError("Relevance labels contain missing/non-numeric values.")

    if not np.allclose(
        label_table["relevance"],
        label_table["relevance"].round()
    ):
        raise ValueError("Relevance labels must be integer grades.")

    label_table["relevance"] = label_table["relevance"].astype(int)

    if not label_table["relevance"].isin([0, 1, 2]).all():
        raise ValueError("Expected relevance grades 0, 1, and 2.")

    # ------------------------------------------------------------
    # 5. FIX COLUMN COLLISION BEFORE MERGE
    # ------------------------------------------------------------

    log("\n5. Removing label columns from feature table before merging...")

    # The feature file may already contain relevance or label columns.
    # These are removed so the authoritative Stage 8 labels can be
    # merged without pandas creating relevance_x / relevance_y.

    label_columns_in_features = [
        col for col in LABEL_CANDIDATES
        if col in features.columns
    ]

    if label_columns_in_features:
        log(
            "Removing existing label-like feature columns: "
            f"{label_columns_in_features}"
        )

        features = features.drop(
            columns=label_columns_in_features
        )

    # ------------------------------------------------------------
    # 6. MERGE
    # ------------------------------------------------------------

    log("\n6. Joining features and relevance labels...")

    data = features.merge(
        label_table,
        on=KEYS,
        how="inner",
        validate="one_to_one"
    )

    if data.empty:
        raise ValueError("No matching feature and relevance records.")

    if "relevance" not in data.columns:
        raise ValueError(
            "Relevance column missing after merge. "
            f"Columns: {list(data.columns)}"
        )

    log(f"Matched training records: {len(data)}")

    log("\nRelevance distribution:")
    log(data["relevance"].value_counts().sort_index().to_string())

    # ------------------------------------------------------------
    # 7. QUERY GROUPS
    # ------------------------------------------------------------

    log("\n7. Checking ranking query groups...")

    if data["query_id"].nunique() < 2:
        raise ValueError("At least two ranking query groups are required.")

    # ------------------------------------------------------------
    # 8. FEATURE LEAKAGE AUDIT
    # ------------------------------------------------------------

    log("\n8. Auditing feature leakage...")

    audited_label_features = set()

    if (
        "feature" in audit.columns
        and "used_for_weak_labels" in audit.columns
    ):
        for _, row in audit.iterrows():
            flag = str(row["used_for_weak_labels"]).strip().lower()

            if flag in {"true", "1", "yes"}:
                audited_label_features.add(str(row["feature"]))

    excluded_features = (
        WEAK_LABEL_FEATURES | audited_label_features
    )

    identifier_columns = {
        "query_id",
        "pair_id",
        "target_a",
        "target_b",
        "cancer",
        "cancer_type",
        "relevance",
        "label",
        "grade",
        "target",
    }

    numeric_candidates = []

    for col in data.columns:
        if col in identifier_columns:
            continue

        converted = pd.to_numeric(data[col], errors="coerce")

        if converted.notna().any():
            numeric_candidates.append(col)

    model_features = [
        col for col in numeric_candidates
        if col not in excluded_features
    ]

    log(f"Numerical candidates: {len(numeric_candidates)}")
    log(f"Leakage features excluded: {len(excluded_features)}")

    if not model_features:
        raise ValueError("No numerical model features remain.")

    # ------------------------------------------------------------
    # 9. FEATURE CLEANING
    # ------------------------------------------------------------

    log("\n9. Cleaning model features...")

    X = data[model_features].copy()

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)

    all_missing = [
        col for col in X.columns
        if X[col].isna().all()
    ]

    if all_missing:
        X = X.drop(columns=all_missing)

    constant_features = [
        col for col in X.columns
        if X[col].nunique(dropna=True) <= 1
    ]

    if constant_features:
        X = X.drop(columns=constant_features)

    if X.shape[1] == 0:
        raise ValueError("No usable model features remain.")

    for col in X.columns:
        median = X[col].median()

        if pd.isna(median):
            median = 0.0

        X[col] = X[col].fillna(median)

    X = X.astype(np.float32)

    log(f"All-missing features removed: {len(all_missing)}")
    log(f"Constant features removed: {len(constant_features)}")
    log(f"Final training features: {X.shape[1]}")

    # ------------------------------------------------------------
    # 10. SORT RANKING GROUPS
    # ------------------------------------------------------------

    log("\n10. Preparing XGBoost ranking groups...")

    data = data.reset_index(drop=True)

    order = np.argsort(
        data["query_id"].to_numpy(),
        kind="stable"
    )

    data = data.iloc[order].reset_index(drop=True)
    X = X.iloc[order].reset_index(drop=True)

    y = data["relevance"].to_numpy(dtype=np.int32)
    query_ids = data["query_id"].to_numpy()

    unique_queries, group_sizes = np.unique(
        query_ids,
        return_counts=True
    )

    group_sizes = group_sizes.astype(int).tolist()

    if sum(group_sizes) != len(data):
        raise ValueError("Ranking group sizes do not match training records.")

    if any(size < 2 for size in group_sizes):
        raise ValueError("Each ranking group must contain at least two records.")

    log(f"Ranking groups: {len(group_sizes)}")
    log(f"Group sizes: {group_sizes}")

    # ------------------------------------------------------------
    # 11. PREFERENCE AUDIT
    # ------------------------------------------------------------

    log("\n11. Auditing pairwise preference records...")

    preferences.to_csv(
        OUTPUT_DIR / "pairwise_preferences_audit.csv",
        index=False
    )

    preference_report = {
        "records": int(len(preferences)),
        "groups": int(preferences["query_id"].nunique()),
        "columns": list(preferences.columns),
        "preferred_pair_column": "preferred_pair",
        "less_preferred_pair_column": "less_preferred_pair",
        "used_as_direct_model_input": False,
    }

    # ------------------------------------------------------------
    # 12. TRAIN XGBOOST
    # ------------------------------------------------------------

    log("\n12. Training XGBoost pairwise ranker...")

    model = XGBRanker(
        objective="rank:pairwise",
        eval_metric="ndcg",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=2,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        reg_alpha=0.0,
        gamma=0.0,
        random_state=42,
        tree_method="hist",
        n_jobs=-1,
        verbosity=1,
    )

    model.fit(
        X,
        y,
        group=group_sizes,
        verbose=False
    )

    log("XGBoost training completed.")

    # ------------------------------------------------------------
    # 13. SAVE MODEL
    # ------------------------------------------------------------

    model_path = OUTPUT_DIR / "xgboost_pairwise_model.json"
    model.save_model(str(model_path))

    log(f"Model saved: {model_path}")

    # ------------------------------------------------------------
    # 14. PREDICTIONS
    # ------------------------------------------------------------

    log("\n13. Generating predictions...")

    predictions = model.predict(X)

    output_columns = [
        col for col in [
            "query_id",
            "pair_id",
            "target_a",
            "target_b",
            "cancer",
            "cancer_type",
            "relevance",
        ]
        if col in data.columns
    ]

    prediction_data = data[output_columns].copy()
    prediction_data["xgboost_score"] = predictions

    prediction_data.to_csv(
        OUTPUT_DIR / "xgboost_pairwise_predictions.csv",
        index=False
    )

    # ------------------------------------------------------------
    # 15. RANKINGS
    # ------------------------------------------------------------

    log("\n14. Creating cancer-specific rankings...")

    prediction_data["rank"] = (
        prediction_data
        .groupby("query_id")["xgboost_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    rankings = prediction_data.sort_values(
        ["query_id", "rank"]
    )

    rankings.to_csv(
        OUTPUT_DIR / "xgboost_pairwise_rankings.csv",
        index=False
    )

    # ------------------------------------------------------------
    # 16. FEATURE IMPORTANCE
    # ------------------------------------------------------------

    log("\n15. Calculating feature importance...")

    gain = model.get_booster().get_score(
        importance_type="gain"
    )

    importance = pd.DataFrame({
        "feature": list(X.columns),
        "gain": [
            float(gain.get(col, 0.0))
            for col in X.columns
        ],
    })

    importance = importance.sort_values(
        "gain",
        ascending=False
    )

    importance.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    # ------------------------------------------------------------
    # 17. IN-SAMPLE NDCG DIAGNOSTIC
    # ------------------------------------------------------------

    log("\n16. Calculating in-sample NDCG...")

    ndcg_values = []

    for query in np.unique(query_ids):

        mask = query_ids == query

        actual = y[mask]
        predicted = predictions[mask]

        predicted_order = np.argsort(-predicted)
        ideal_order = np.argsort(-actual)

        discounts = 1.0 / np.log2(
            np.arange(2, len(actual) + 2)
        )

        dcg = np.sum(
            (2 ** actual[predicted_order] - 1) * discounts
        )

        ideal_dcg = np.sum(
            (2 ** actual[ideal_order] - 1) * discounts
        )

        if ideal_dcg > 0:
            ndcg_values.append(float(dcg / ideal_dcg))

    mean_ndcg = (
        float(np.mean(ndcg_values))
        if ndcg_values else None
    )

    metrics = {
        "model": "XGBRanker",
        "objective": "rank:pairwise",
        "training_records": int(len(data)),
        "ranking_groups": int(len(group_sizes)),
        "features": int(X.shape[1]),
        "mean_in_sample_ndcg": mean_ndcg,
        "per_group_in_sample_ndcg": ndcg_values,
        "evaluation_type": "IN_SAMPLE_TRAINING_DIAGNOSTIC",
        "independent_validation_performed": False,
        "clinical_ground_truth_available": False,
        "weak_labels_used": True,
    }

    save_json(
        OUTPUT_DIR / "training_metrics.json",
        metrics
    )

    # ------------------------------------------------------------
    # 18. EXPORT TRAINING DATA
    # ------------------------------------------------------------

    training_data = data[
        ["query_id", "pair_id", "relevance"]
    ].copy()

    for col in X.columns:
        training_data[col] = X[col].to_numpy()

    training_data.to_csv(
        OUTPUT_DIR / "training_data.csv",
        index=False
    )

    # ------------------------------------------------------------
    # 19. FINAL REPORT
    # ------------------------------------------------------------

    report = {
        "stage": 9,
        "name": "XGBoost Pairwise Ranking",
        "status": "SUCCESS",
        "algorithm": "XGBRanker",
        "objective": "rank:pairwise",
        "training_records": int(len(data)),
        "ranking_groups": int(len(group_sizes)),
        "group_sizes": group_sizes,
        "feature_count": int(X.shape[1]),
        "features_used": list(X.columns),
        "excluded_label_features": sorted(excluded_features),
        "all_missing_features_removed": all_missing,
        "constant_features_removed": constant_features,
        "preference_audit": preference_report,
        "mean_in_sample_ndcg": mean_ndcg,
        "independent_validation": False,
        "clinical_ground_truth": False,
        "scientific_limitation": (
            "The model uses weak evidence-derived relevance labels. "
            "Training rankings and NDCG are not independent clinical validation."
        ),
    }

    save_json(
        OUTPUT_DIR / "report.json",
        report
    )

    # ------------------------------------------------------------
    # 20. COMPLETION
    # ------------------------------------------------------------

    log("\n" + "=" * 72)
    log("STAGE 9 COMPLETED SUCCESSFULLY")
    log("=" * 72)

    log(f"Training records: {len(data)}")
    log(f"Ranking groups: {len(group_sizes)}")
    log(f"Features used: {X.shape[1]}")
    log("Algorithm: XGBoost XGBRanker")
    log("Objective: rank:pairwise")
    log(f"Output directory: {OUTPUT_DIR}")

    log("\nIndependent validation: NOT PERFORMED")
    log("Clinical ground-truth labels: NOT AVAILABLE")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        log("\n" + "=" * 72)
        log("STAGE 9 FAILED")
        log("=" * 72)
        log(f"Error: {error}")
        traceback.print_exc()
        sys.exit(1)