import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

STAGE9_DIR = ROOT / "results" / "ml_pipeline" / "stage9"
STAGE10_DIR = ROOT / "results" / "ml_pipeline" / "stage10"

EVIDENCE_FILE = (
    ROOT
    / "results"
    / "biological_evidence"
    / "integrated_pair_evidence"
    / "cancer_specific_integrated_pair_evidence.csv"
)

OUTPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage11"

PREDICTIONS_FILE = STAGE9_DIR / "xgboost_pairwise_predictions.csv"
RANKINGS_FILE = STAGE9_DIR / "xgboost_pairwise_rankings.csv"
EVALUATION_FILE = STAGE10_DIR / "evaluation_report.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_column(df, candidates):
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def normalize_key(series):
    return (
        series.astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
    )


def load_csv(path, required=True):
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required file not found: {path}")
        return None

    return pd.read_csv(path)


def identify_group_column(df):
    return find_column(
        df,
        [
            "cancer",
            "cancer_context",
            "cancer_type",
            "query_id",
            "group_id",
            "ranking_group",
        ],
    )


def identify_score_column(df):
    return find_column(
        df,
        [
            "xgboost_score",
            "prediction",
            "predicted_score",
            "score",
            "rank_score",
        ],
    )


def identify_pair_column(df):
    return find_column(
        df,
        [
            "pair_id",
            "target_pair",
            "candidate_pair",
            "pair",
        ],
    )


def identify_gene_columns(df):
    gene_a = find_column(
        df,
        [
            "gene_a",
            "gene1",
            "target_a",
            "target_1",
            "target1",
            "gene_1",
        ],
    )

    gene_b = find_column(
        df,
        [
            "gene_b",
            "gene2",
            "target_b",
            "target_2",
            "target2",
            "gene_2",
        ],
    )

    return gene_a, gene_b


def add_pair_key(df):
    pair_col = identify_pair_column(df)

    if pair_col:
        df["_pair_key"] = normalize_key(df[pair_col])
        return df, True

    gene_a, gene_b = identify_gene_columns(df)

    if gene_a and gene_b:
        first = normalize_key(df[gene_a])
        second = normalize_key(df[gene_b])

        df["_pair_key"] = [
            "|".join(sorted([a, b]))
            for a, b in zip(first, second)
        ]

        return df, True

    return df, False


def main():
    print("=" * 68)
    print("BSPAI STAGE 11 - FINAL XGBOOST TARGET-PAIR RANKINGS")
    print("=" * 68)

    print("\n1. Loading Stage 9 XGBoost predictions...")

    predictions = load_csv(PREDICTIONS_FILE)
    previous_rankings = load_csv(RANKINGS_FILE, required=False)

    print(f"Prediction records: {len(predictions)}")

    print("\n2. Identifying prediction columns...")

    group_col = identify_group_column(predictions)
    score_col = identify_score_column(predictions)

    if group_col is None:
        raise ValueError(
            "Cancer or ranking-group column not found in predictions."
        )

    if score_col is None:
        raise ValueError(
            "XGBoost prediction score column not found."
        )

    predictions, has_pair_key = add_pair_key(predictions)

    if not has_pair_key:
        raise ValueError(
            "Could not identify a pair identifier or two target-gene "
            "columns in the Stage 9 predictions."
        )

    predictions[score_col] = pd.to_numeric(
        predictions[score_col],
        errors="coerce"
    )

    predictions = predictions.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna(
        subset=[group_col, score_col, "_pair_key"]
    )

    predictions[group_col] = predictions[group_col].astype(str)

    if predictions.duplicated(
        subset=[group_col, "_pair_key"]
    ).any():
        raise ValueError(
            "Duplicate cancer-specific target-pair predictions found. "
            "Resolve duplicates before producing final rankings."
        )

    print(f"Cancer/group column: {group_col}")
    print(f"XGBoost score column: {score_col}")
    print(f"Valid prediction records: {len(predictions)}")

    print("\n3. Checking Stage 9 ranking output...")

    if previous_rankings is not None:
        print(
            "Existing Stage 9 ranking file found. "
            "Final order will be recalculated directly from "
            "the XGBoost prediction scores."
        )
    else:
        print(
            "Stage 9 ranking file unavailable. "
            "Using the saved XGBoost predictions."
        )

    print("\n4. Loading integrated biological evidence...")

    evidence = load_csv(EVIDENCE_FILE, required=False)

    evidence_merge_status = "not_available"
    evidence_match_count = 0

    if evidence is not None:
        evidence, evidence_has_pair_key = add_pair_key(evidence)

        evidence_group_col = identify_group_column(evidence)

        if evidence_has_pair_key and evidence_group_col:
            evidence["_group_key"] = (
                evidence[evidence_group_col].astype(str).str.lower()
            )

            predictions["_group_key"] = (
                predictions[group_col].astype(str).str.lower()
            )

            evidence = evidence.drop_duplicates(
                subset=["_group_key", "_pair_key"]
            )

            evidence_columns = [
                c for c in evidence.columns
                if c not in [
                    "_group_key",
                    "_pair_key",
                    evidence_group_col,
                ]
            ]

            evidence_for_merge = evidence[
                ["_group_key", "_pair_key"] + evidence_columns
            ]

            enriched = predictions.merge(
                evidence_for_merge,
                on=["_group_key", "_pair_key"],
                how="left",
                validate="one_to_one",
                suffixes=("", "_evidence"),
            )

            evidence_columns_present = [
                c for c in evidence_columns
                if c in enriched.columns
            ]

            if evidence_columns_present:
                evidence_match_count = int(
                    enriched[evidence_columns_present]
                    .notna()
                    .any(axis=1)
                    .sum()
                )

            evidence_merge_status = "matched_by_cancer_and_pair"

            print(f"Integrated evidence rows: {len(evidence)}")
            print(f"Predictions enriched: {evidence_match_count}")

        else:
            enriched = predictions.copy()

            evidence_merge_status = (
                "skipped_missing_cancer_or_pair_identifier"
            )

            print(
                "Evidence enrichment skipped: compatible cancer "
                "and pair identifiers were not both found."
            )

    else:
        enriched = predictions.copy()

        print(
            "Integrated evidence file unavailable. "
            "Producing rankings from verified XGBoost predictions only."
        )

    print("\n5. Generating final cancer-specific rankings...")

    enriched = enriched.sort_values(
        [group_col, score_col],
        ascending=[True, False],
        kind="mergesort"
    ).copy()

    enriched["xgboost_rank"] = (
        enriched.groupby(group_col)[score_col]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    enriched["ranking_method"] = "XGBoost XGBRanker rank:pairwise"

    enriched["ranking_interpretation"] = (
        "Model-predicted relative target-pair priority; "
        "not clinical efficacy or safety probability."
    )

    enriched = enriched.sort_values(
        [group_col, "xgboost_rank"]
    )

    print("\n6. Creating cancer-specific output files...")

    cancer_summaries = []

    for cancer, group in enriched.groupby(group_col):
        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "_",
            str(cancer).strip().lower()
        )

        cancer_file = (
            OUTPUT_DIR / f"{safe_name}_xgboost_rankings.csv"
        )

        group.to_csv(cancer_file, index=False)

        top_pair = group.iloc[0]

        cancer_summaries.append({
            "cancer": str(cancer),
            "candidate_pairs": int(len(group)),
            "top_ranked_pair": str(top_pair["_pair_key"]),
            "top_xgboost_score": float(top_pair[score_col]),
            "ranking_method": "XGBoost XGBRanker rank:pairwise",
        })

        print(
            f"{cancer}: {len(group)} pairs; "
            f"top pair={top_pair['_pair_key']}"
        )

    print("\n7. Creating combined final rankings...")

    combined_file = OUTPUT_DIR / "final_xgboost_rankings.csv"

    enriched.to_csv(combined_file, index=False)

    top_20 = (
        enriched.groupby(group_col, group_keys=False)
        .head(20)
        .copy()
    )

    top_20.to_csv(
        OUTPUT_DIR / "top20_pairs_per_cancer.csv",
        index=False
    )

    print("\n8. Creating ranking summary...")

    summary_df = pd.DataFrame(cancer_summaries)

    summary_df.to_csv(
        OUTPUT_DIR / "cancer_ranking_summary.csv",
        index=False
    )

    print("\n9. Checking evaluation status...")

    evaluation_status = "not_available"

    if EVALUATION_FILE.exists():
        with open(
            EVALUATION_FILE,
            "r",
            encoding="utf-8"
        ) as file:
            evaluation = json.load(file)

        evaluation_status = evaluation.get(
            "validation_type",
            "available_but_unspecified"
        )

    print(f"Evaluation status: {evaluation_status}")

    print("\n10. Saving Stage 11 report...")

    report = {
        "stage": 11,
        "stage_name": "Final XGBoost Cancer-Specific Target-Pair Rankings",
        "status": "completed",
        "algorithm": "XGBoost XGBRanker",
        "objective": "rank:pairwise",
        "ranking_source": "Stage 9 saved XGBoost predictions",
        "ranking_score_column": str(score_col),
        "ranking_group_column": str(group_col),
        "total_ranked_records": int(len(enriched)),
        "cancer_groups": cancer_summaries,
        "biological_evidence_file_available": evidence is not None,
        "biological_evidence_merge_status": evidence_merge_status,
        "predictions_with_matched_evidence": evidence_match_count,
        "evaluation_status": evaluation_status,
        "independent_validation_performed": False,
        "clinical_ground_truth_available": False,
        "clinical_efficacy_established": False,
        "ranking_interpretation": (
            "These rankings order candidate target pairs using "
            "the trained XGBoost model scores. They are research "
            "prioritization outputs, not validated predictions "
            "of clinical efficacy, safety, or antibody compatibility."
        ),
        "output_directory": str(OUTPUT_DIR),
    }

    with open(
        OUTPUT_DIR / "stage11_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4, default=str)

    print("\nSTAGE 11 COMPLETED SUCCESSFULLY")
    print("=" * 68)
    print(f"Total ranked records: {len(enriched)}")
    print(f"Cancer groups: {enriched[group_col].nunique()}")
    print("Ranking algorithm: XGBoost pairwise ranking")
    print("Alternative ranking algorithms: NOT USED")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 68)


if __name__ == "__main__":
    main()
