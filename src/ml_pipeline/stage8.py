from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd


# ============================================================
# BSPAI STAGE 8
# Evidence-derived pairwise preference preparation
# For XGBoost XGBRanker objective=rank:pairwise
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

STAGE7_FILE = (
    ROOT / "results" / "ml_pipeline" / "stage7" / "dataset.csv"
)

INTEGRATED_FILE = (
    ROOT / "results" / "biological_evidence"
    / "integrated_pair_evidence"
    / "cancer_specific_integrated_pair_evidence.csv"
)

OUTPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage8"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUTS = {
    "features": OUTPUT_DIR / "model_features.csv",
    "preferences": OUTPUT_DIR / "pairwise_preferences.csv",
    "labels": OUTPUT_DIR / "relevance_labels.csv",
    "provenance": OUTPUT_DIR / "label_provenance.csv",
    "groups": OUTPUT_DIR / "ranking_groups.csv",
    "audit": OUTPUT_DIR / "feature_audit.csv",
    "report": OUTPUT_DIR / "report.json",
}

# Evidence features must have interpretable directions.
# Unknown numerical columns are not used to create labels.
POSITIVE_FEATURES = {
    "pair_coexpression_mean": 1,
    "pair_coexpression_product": 1,
    "pair_mean_expression": 1,
    "string_score": 1,
    "string_score_normalized": 1,
    "double_positive_fraction": 1,
    "double_positive": 1,
    "jaccard": 1,
    "tumor_expression": 1,
    "tumour_expression": 1,
    "tumor_detection": 1,
    "tumour_detection": 1,
    "tumor_normal_difference": 1,
    "tumour_normal_difference": 1,
    "tumor_normal_logfc": 1,
    "tumour_normal_logfc": 1,
}

NEGATIVE_FEATURES = {
    "normal_tissue_expression": -1,
    "normal_expression": -1,
    "normal_tissue_rna": -1,
    "normal_tissue_ihc": -1,
    "normal_tissue_protein": -1,
}

# Only these explicitly interpretable columns can support labels.
# Other columns remain available as model features, but do not
# automatically create biological preferences.


def norm_name(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def find_column(df, aliases):
    mapping = {norm_name(c): c for c in df.columns}

    for alias in aliases:
        if norm_name(alias) in mapping:
            return mapping[norm_name(alias)]

    return None


def find_cancer_column(df):
    return find_column(
        df,
        ["cancer", "dataset", "cancer_type", "cancer_context"],
    )


def find_target_columns(df):
    a = find_column(df, ["target_A", "gene_A", "antigen_A"])
    b = find_column(df, ["target_B", "gene_B", "antigen_B"])

    if a is None or b is None:
        raise ValueError(
            "Could not identify target_A and target_B columns."
        )

    return a, b


def canonical_pair(a, b):
    a = str(a).strip().upper()
    b = str(b).strip().upper()

    return "__".join(sorted([a, b]))


def load_csv(path, description):
    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found:\n{path}"
        )

    return pd.read_csv(path)


def aggregate_integrated_evidence(df):
    cancer_col = find_cancer_column(df)
    target_a, target_b = find_target_columns(df)

    if cancer_col is None:
        raise ValueError(
            "Cancer column not found in integrated evidence."
        )

    data = df.copy()

    data["cancer_key"] = data[cancer_col].astype(str).str.strip().str.lower()

    data["pair_key"] = [
        canonical_pair(a, b)
        for a, b in zip(data[target_a], data[target_b])
    ]

    numeric = data.select_dtypes(include=[np.number]).columns.tolist()

    excluded = {
        norm_name(cancer_col),
        norm_name(target_a),
        norm_name(target_b),
    }

    numeric = [
        c for c in numeric
        if norm_name(c) not in excluded
    ]

    if not numeric:
        raise ValueError(
            "No numeric integrated evidence columns found."
        )

    # Aggregate repeated group-context observations.
    # Median prevents large group sizes from dominating merely
    # because a pair occurs in multiple contexts.
    aggregated = (
        data.groupby(["cancer_key", "pair_key"])[numeric]
        .median()
        .reset_index()
    )

    return aggregated


def match_evidence_features(df):
    selected = {}

    for column in df.columns:
        name = norm_name(column)

        if name in POSITIVE_FEATURES:
            selected[column] = 1

        elif name in NEGATIVE_FEATURES:
            selected[column] = -1

    return selected


def make_feature_table(stage7, integrated):
    cancer_col = find_cancer_column(stage7)
    target_a, target_b = find_target_columns(stage7)

    if cancer_col is None:
        raise ValueError("Cancer column missing from Stage 7 dataset.")

    data = stage7.copy()

    data["cancer_key"] = (
        data[cancer_col].astype(str).str.strip().str.lower()
    )

    data["pair_key"] = [
        canonical_pair(a, b)
        for a, b in zip(data[target_a], data[target_b])
    ]

    if data.duplicated(["cancer_key", "pair_key"]).any():
        raise ValueError(
            "Duplicate cancer-pair records found in Stage 7."
        )

    # Identify numeric model features.
    numeric_columns = data.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    excluded = {
        norm_name(cancer_col),
        norm_name(target_a),
        norm_name(target_b),
    }

    feature_columns = [
        c for c in numeric_columns
        if norm_name(c) not in excluded
    ]

    if not feature_columns:
        raise ValueError("No numeric Stage 7 features found.")

    # Merge aggregated integrated evidence.
    merged = data.merge(
        integrated,
        on=["cancer_key", "pair_key"],
        how="left",
        suffixes=("", "_integrated"),
    )

    # Preserve the Stage 7 feature set as model inputs.
    feature_columns = [
        c for c in feature_columns
        if c in merged.columns
    ]

    for c in feature_columns:
        merged[c] = pd.to_numeric(
            merged[c], errors="coerce"
        )

    merged[feature_columns] = (
        merged[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
    )

    return merged, feature_columns, target_a, target_b


def select_label_evidence(df, stage7_features):
    evidence = match_evidence_features(df)

    # Remove any duplicate evidence names caused by merging.
    usable = {}

    for column, direction in evidence.items():
        if column in df.columns:
            usable[column] = direction

    # Evidence dimensions must be distinct.
    if len(usable) < 2:
        raise ValueError(
            "Fewer than two interpretable biological evidence "
            "dimensions were detected. Cannot construct defensible "
            "pairwise preferences automatically.\n"
            f"Detected: {list(usable.keys())}"
        )

    return usable


def create_pairwise_preferences(df, evidence_directions):
    preferences = []
    provenance = []

    for cancer, group in df.groupby("cancer_key"):
        group = group.reset_index(drop=True)

        for i in range(len(group)):
            for j in range(i + 1, len(group)):

                row_a = group.iloc[i]
                row_b = group.iloc[j]

                comparisons = []
                evidence_used = []

                for feature, direction in evidence_directions.items():
                    va = row_a.get(feature)
                    vb = row_b.get(feature)

                    if pd.isna(va) or pd.isna(vb):
                        continue

                    va = float(va) * direction
                    vb = float(vb) * direction

                    # A comparison is meaningful only when the
                    # values differ beyond numerical noise.
                    tolerance = max(
                        1e-9,
                        1e-6 * max(abs(va), abs(vb), 1.0),
                    )

                    if va > vb + tolerance:
                        comparisons.append(1)
                        evidence_used.append(feature)

                    elif vb > va + tolerance:
                        comparisons.append(-1)
                        evidence_used.append(feature)

                    else:
                        comparisons.append(0)

                if len(evidence_used) < 2:
                    continue

                positive = sum(x == 1 for x in comparisons)
                negative = sum(x == -1 for x in comparisons)

                # Require agreement across at least two independent
                # evidence dimensions. Disagreements are discarded.
                if positive >= 2 and negative == 0:
                    winner = row_a["pair_key"]
                    loser = row_b["pair_key"]
                    preference = 1

                elif negative >= 2 and positive == 0:
                    winner = row_b["pair_key"]
                    loser = row_a["pair_key"]
                    preference = 1

                else:
                    continue

                preferences.append({
                    "cancer": cancer,
                    "query_id": cancer,
                    "preferred_pair": winner,
                    "less_preferred_pair": loser,
                    "preference": preference,
                    "supporting_dimensions": len(evidence_used),
                    "supporting_features": ";".join(
                        sorted(set(evidence_used))
                    ),
                    "label_type": "weak_evidence_derived",
                })

                provenance.append({
                    "cancer": cancer,
                    "preferred_pair": winner,
                    "less_preferred_pair": loser,
                    "supporting_features": ";".join(
                        sorted(set(evidence_used))
                    ),
                    "positive_evidence_comparisons": positive,
                    "negative_evidence_comparisons": negative,
                    "label_method": (
                        "Concordant Pareto-style evidence dominance; "
                        "no weighted composite score"
                    ),
                    "clinical_ground_truth": False,
                })

    return pd.DataFrame(preferences), pd.DataFrame(provenance)


def create_relevance_labels(df, preferences):
    rows = []

    for cancer, group in df.groupby("cancer_key"):
        pairs = group["pair_key"].tolist()

        wins = {p: 0 for p in pairs}
        losses = {p: 0 for p in pairs}

        local = preferences[
            preferences["cancer"] == cancer
        ]

        for _, item in local.iterrows():
            wins[item["preferred_pair"]] += 1
            losses[item["less_preferred_pair"]] += 1

        for pair in pairs:
            # Relevance grade is based on weak preference outcomes.
            # It is not a clinical efficacy or suitability score.
            if wins[pair] > losses[pair]:
                relevance = 2
            elif wins[pair] == losses[pair] and wins[pair] > 0:
                relevance = 1
            else:
                relevance = 0

            rows.append({
                "cancer": cancer,
                "query_id": cancer,
                "pair_id": pair,
                "relevance": relevance,
                "weak_preference_wins": wins[pair],
                "weak_preference_losses": losses[pair],
                "label_type": "weak_evidence_derived",
            })

    return pd.DataFrame(rows)


def main():
    print("=" * 70)
    print("BSPAI STAGE 8 - COMPLETE PAIRWISE DATA PREPARATION")
    print("=" * 70)

    stage7 = load_csv(STAGE7_FILE, "Stage 7 dataset")
    integrated_raw = load_csv(
        INTEGRATED_FILE,
        "Integrated biological evidence",
    )

    print("Stage 7 rows:", len(stage7))
    print("Integrated evidence rows:", len(integrated_raw))

    integrated = aggregate_integrated_evidence(integrated_raw)

    data, feature_columns, target_a, target_b = make_feature_table(
        stage7,
        integrated,
    )

    print("Cancer-specific pair records:", len(data))
    print("Numeric model features:", len(feature_columns))

    evidence_directions = select_label_evidence(
        data,
        feature_columns,
    )

    print(
        "Evidence dimensions used for weak labels:",
        list(evidence_directions.keys()),
    )

    preferences, provenance = create_pairwise_preferences(
        data,
        evidence_directions,
    )

    if preferences.empty:
        raise RuntimeError(
            "No defensible pairwise preferences could be generated. "
            "Do not proceed to model training."
        )

    labels = create_relevance_labels(data, preferences)

    # Model feature export.
    model_features = data[
        ["cancer_key", "pair_key", target_a, target_b]
        + feature_columns
    ].copy()

    model_features.rename(
        columns={
            "cancer_key": "query_id",
            "pair_key": "pair_id",
        },
        inplace=True,
    )

    # Remove constants from model input.
    constant_features = [
        c for c in feature_columns
        if model_features[c].nunique(dropna=True) <= 1
    ]

    usable_features = [
        c for c in feature_columns
        if c not in constant_features
    ]

    if not usable_features:
        raise RuntimeError("No nonconstant model features available.")

    # Median imputation, fitted only on this preparation dataset.
    # Stage 10 must refit preprocessing within each validation split.
    for c in usable_features:
        median = model_features[c].median()

        if pd.isna(median):
            raise RuntimeError(
                f"Feature {c} contains no usable numeric values."
            )

        model_features[c] = model_features[c].fillna(median)

    # Join labels to features.
    training = model_features.merge(
        labels,
        on=["query_id", "pair_id"],
        how="inner",
        validate="one_to_one",
    )

    training = training.sort_values(
        ["query_id", "relevance", "pair_id"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    # Ranking group sizes for XGBRanker.
    group_table = (
        training.groupby("query_id")
        .size()
        .reset_index(name="group_size")
    )

    # Label audit.
    label_counts = (
        training.groupby(["query_id", "relevance"])
        .size()
        .reset_index(name="count")
    )

    feature_audit = []

    for feature in usable_features:
        feature_audit.append({
            "feature": feature,
            "missing_after_imputation": int(
                training[feature].isna().sum()
            ),
            "unique_values": int(
                training[feature].nunique(dropna=True)
            ),
            "constant": bool(
                training[feature].nunique(dropna=True) <= 1
            ),
            "used_for_weak_labels": feature in evidence_directions,
            "label_direction": evidence_directions.get(feature, 0),
        })

    feature_audit = pd.DataFrame(feature_audit)

    # Save all artifacts.
    training.to_csv(OUTPUTS["features"], index=False)
    preferences.to_csv(OUTPUTS["preferences"], index=False)
    labels.to_csv(OUTPUTS["labels"], index=False)
    provenance.to_csv(OUTPUTS["provenance"], index=False)
    group_table.to_csv(OUTPUTS["groups"], index=False)
    feature_audit.to_csv(OUTPUTS["audit"], index=False)

    # --------------------------------------------------------
    # Readiness checks
    # --------------------------------------------------------

    cancer_count = training["query_id"].nunique()

    groups_with_multiple_grades = 0

    for _, group in training.groupby("query_id"):
        if group["relevance"].nunique() >= 2:
            groups_with_multiple_grades += 1

    report = {
        "stage": 8,
        "method": "XGBoost XGBRanker",
        "objective": "rank:pairwise",
        "label_method": (
            "Weak evidence-derived preferences using concordant "
            "biological evidence dominance"
        ),
        "clinical_ground_truth_available": False,
        "mathematical_weighted_ranking_used": False,
        "stage7_records": int(len(stage7)),
        "integrated_evidence_rows": int(len(integrated_raw)),
        "training_records": int(len(training)),
        "cancer_contexts": int(cancer_count),
        "cancer_names": sorted(
            training["query_id"].unique().tolist()
        ),
        "feature_count_before_filtering": int(len(feature_columns)),
        "constant_features_removed": constant_features,
        "usable_feature_count": int(len(usable_features)),
        "weak_pairwise_preferences": int(len(preferences)),
        "relevance_label_count": int(len(labels)),
        "relevance_distribution": {
            str(k): int(v)
            for k, v in training["relevance"]
            .value_counts().sort_index().to_dict().items()
        },
        "ranking_groups": group_table.to_dict(orient="records"),
        "groups_with_multiple_relevance_grades": int(
            groups_with_multiple_grades
        ),
        "evidence_dimensions": list(evidence_directions.keys()),
        "training_ready": bool(
            len(preferences) > 0
            and len(usable_features) > 0
            and groups_with_multiple_grades == cancer_count
        ),
        "model_trained": False,
        "limitations": [
            "Generated labels are weak supervision, not clinical ground truth.",
            "The model will learn evidence-derived preferences.",
            "Only three cancer-specific ranking query groups are available.",
            "Independent biological validation is still required.",
            "Stage 10 must use query-aware validation and must not "
            "claim generalization from only three query groups.",
        ],
    }

    with open(OUTPUTS["report"], "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, default=str)

    print("\n" + "=" * 70)
    print("STAGE 8 RESULTS")
    print("=" * 70)

    print("Training records:", len(training))
    print("Cancer contexts:", cancer_count)
    print("Model features:", len(usable_features))
    print("Weak pairwise preferences:", len(preferences))
    print("Relevance labels:", len(labels))
    print("Groups with multiple relevance grades:",
          groups_with_multiple_grades)
    print("Training ready:", report["training_ready"])
    print("Model trained:", report["model_trained"])

    print("\nLabel distribution:")
    print(training["relevance"].value_counts().sort_index())

    print("\nOutputs saved to:")
    print(OUTPUT_DIR)

    print("\nIMPORTANT:")
    print(
        "These are evidence-derived weak labels, "
        "not experimentally validated clinical preferences."
    )

    if not report["training_ready"]:
        print("\nSTAGE 9 TRAINING BLOCKED.")
        print(
            "At least one cancer query lacks multiple relevance grades."
        )
        sys.exit(2)

    print("\nSTAGE 8 COMPLETED.")
    print("Dataset prepared for Stage 9 XGBoost pairwise training.")


if __name__ == "__main__":
    main()
