import json
from pathlib import Path
from datetime import datetime

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "results" / "ml_pipeline"

STAGE8 = RESULTS / "stage8"
STAGE9 = RESULTS / "stage9"
STAGE10 = RESULTS / "stage10"
STAGE11 = RESULTS / "stage11"

OUTPUT = RESULTS / "stage12"

OUTPUT.mkdir(parents=True, exist_ok=True)


def load_json(path):
    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        print(f"Warning: Could not read {path.name}: {error}")
        return None


def load_csv(path):
    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception as error:
        print(f"Warning: Could not read {path.name}: {error}")
        return None


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)


def stage_file_status(stage_dir):
    if not stage_dir.exists():
        return {
            "directory_exists": False,
            "files": [],
        }

    files = []

    for path in sorted(stage_dir.iterdir()):
        if path.is_file():
            files.append({
                "file": path.name,
                "size_bytes": path.stat().st_size,
            })

    return {
        "directory_exists": True,
        "files": files,
    }


def main():
    print("=" * 70)
    print("BSPAI STAGE 12 - FINAL PROJECT REPORT")
    print("=" * 70)

    print("\n1. Checking previous stage outputs...")

    stage8_report = load_json(STAGE8 / "report.json")
    stage9_report = load_json(STAGE9 / "report.json")
    stage10_report = load_json(STAGE10 / "evaluation_report.json")
    stage11_report = load_json(STAGE11 / "stage11_report.json")

    stage_reports = {
        "stage8": stage8_report,
        "stage9": stage9_report,
        "stage10": stage10_report,
        "stage11": stage11_report,
    }

    stage_status = {}

    for stage, report in stage_reports.items():
        stage_status[stage] = (
            "report_available" if report is not None
            else "report_missing"
        )

        print(f"{stage}: {stage_status[stage]}")

    print("\n2. Loading final XGBoost rankings...")

    rankings = load_csv(
        STAGE11 / "final_xgboost_rankings.csv"
    )

    summary = load_csv(
        STAGE11 / "cancer_ranking_summary.csv"
    )

    top20 = load_csv(
        STAGE11 / "top20_pairs_per_cancer.csv"
    )

    if rankings is None or rankings.empty:
        raise FileNotFoundError(
            "Stage 11 final rankings are missing or empty. "
            "Run Stage 11 successfully before Stage 12."
        )

    print(f"Final ranking records: {len(rankings)}")

    print("\n3. Checking cancer ranking groups...")

    cancer_col = next(
        (
            col for col in [
                "cancer",
                "cancer_context",
                "cancer_type",
                "query_id",
                "group_id",
                "ranking_group",
            ]
            if col in rankings.columns
        ),
        None
    )

    if cancer_col is None:
        raise ValueError(
            "Cancer or ranking-group column missing from "
            "Stage 11 rankings."
        )

    cancer_counts = (
        rankings.groupby(cancer_col)
        .size()
        .to_dict()
    )

    cancer_summary = []

    for cancer, count in cancer_counts.items():
        group = rankings[
            rankings[cancer_col].astype(str) == str(cancer)
        ]

        score_col = next(
            (
                col for col in [
                    "xgboost_score",
                    "prediction",
                    "predicted_score",
                    "score",
                    "rank_score",
                ]
                if col in group.columns
            ),
            None
        )

        pair_col = next(
            (
                col for col in [
                    "_pair_key",
                    "pair_id",
                    "target_pair",
                    "candidate_pair",
                    "pair",
                ]
                if col in group.columns
            ),
            None
        )

        rank_col = next(
            (
                col for col in [
                    "xgboost_rank",
                    "rank",
                ]
                if col in group.columns
            ),
            None
        )

        if rank_col:
            group = group.sort_values(rank_col)
        elif score_col:
            group = group.sort_values(
                score_col,
                ascending=False
            )

        first = group.iloc[0]

        cancer_summary.append({
            "cancer": str(cancer),
            "candidate_pairs": int(count),
            "top_ranked_pair": (
                str(first[pair_col])
                if pair_col else "identifier unavailable"
            ),
            "top_xgboost_score": (
                float(first[score_col])
                if score_col and pd.notna(first[score_col])
                else None
            ),
        })

    cancer_summary_df = pd.DataFrame(cancer_summary)

    cancer_summary_df.to_csv(
        OUTPUT / "final_cancer_summary.csv",
        index=False
    )

    print(f"Cancer groups: {len(cancer_summary)}")

    for item in cancer_summary:
        print(
            f"{item['cancer']}: "
            f"{item['candidate_pairs']} pairs; "
            f"top pair={item['top_ranked_pair']}"
        )

    print("\n4. Checking XGBoost model...")

    model_file = STAGE9 / "xgboost_pairwise_model.json"

    model_exists = model_file.exists()

    print(f"Saved XGBoost model available: {model_exists}")

    print("\n5. Checking Stage 10 evaluation...")

    evaluation = stage10_report or {}

    evaluation_type = evaluation.get(
        "validation_type",
        "not documented"
    )

    independent_validation = evaluation.get(
        "independent_validation_performed",
        False
    )

    clinical_labels = evaluation.get(
        "clinical_ground_truth_available",
        False
    )

    print(f"Evaluation type: {evaluation_type}")
    print(f"Independent validation: {independent_validation}")
    print(f"Clinical labels available: {clinical_labels}")

    print("\n6. Checking biological evidence integration...")

    evidence_status = (
        stage11_report.get(
            "biological_evidence_merge_status",
            "not documented"
        )
        if stage11_report else "stage11 report missing"
    )

    evidence_matches = (
        stage11_report.get(
            "predictions_with_matched_evidence",
            0
        )
        if stage11_report else 0
    )

    evidence_available = (
        stage11_report.get(
            "biological_evidence_file_available",
            False
        )
        if stage11_report else False
    )

    print(f"Evidence file available: {evidence_available}")
    print(f"Evidence matching status: {evidence_status}")
    print(f"Matched prediction records: {evidence_matches}")

    print("\n7. Creating final project limitations...")

    limitations = [
        (
            "The model uses weak evidence-derived relevance labels, "
            "not clinically validated pairwise preference labels."
        ),
        (
            "The evaluation is in-sample descriptive evaluation. "
            "Independent validation has not been performed."
        ),
        (
            "The three cancer ranking groups contain only 136 "
            "candidate pairs each."
        ),
        (
            "The high NDCG and pairwise concordance values measure "
            "agreement with the training labels on the same records. "
            "They do not establish clinical prediction accuracy."
        ),
        (
            "Stage 11 reported zero matched prediction records "
            "during integrated biological evidence enrichment. "
            "The final rankings therefore rely on XGBoost scores "
            "without successfully attached evidence records."
        ),
        (
            "Single-cell RNA expression does not establish surface "
            "protein abundance, accessibility, or protein-level "
            "co-localization."
        ),
        (
            "STRING functional associations do not establish "
            "direct protein binding or bispecific antibody "
            "compatibility."
        ),
        (
            "Normal-tissue RNA and IHC evidence are screening "
            "evidence and do not independently prove target safety."
        ),
        (
            "The colorectal dataset is small and represents "
            "one patient."
        ),
        (
            "The breast cancer dataset lacks a normal control group "
            "and is metastatic-heavy."
        ),
        (
            "Liver tumor-versus-normal metadata coding remains "
            "provisional pending source verification."
        ),
        (
            "Individual-cell ranking for bispecific target expression "
            "has not been implemented as a separate validated task."
        ),
        (
            "No experimental validation of the proposed target pairs "
            "has been performed."
        ),
    ]

    limitations_df = pd.DataFrame({
        "limitation": limitations
    })

    limitations_df.to_csv(
        OUTPUT / "scientific_limitations.csv",
        index=False
    )

    print(f"Documented limitations: {len(limitations)}")

    print("\n8. Creating stage completion inventory...")

    stage_directories = {
        "Stage 8": STAGE8,
        "Stage 9": STAGE9,
        "Stage 10": STAGE10,
        "Stage 11": STAGE11,
        "Stage 12": OUTPUT,
    }

    inventory = {}

    for stage, directory in stage_directories.items():
        inventory[stage] = stage_file_status(directory)

    save_json(
        inventory,
        OUTPUT / "project_file_inventory.json"
    )

    print("\n9. Creating final report...")

    final_report = {
        "project": "BiSpec Pairwise AI",
        "abbreviation": "BSPAI",
        "report_generated": datetime.now().isoformat(
            timespec="seconds"
        ),
        "project_status": (
            "ML pipeline executed; scientific validation "
            "and evidence integration remain incomplete."
        ),
        "ranking_algorithm": {
            "algorithm": "XGBoost XGBRanker",
            "objective": "rank:pairwise",
            "model_file": str(model_file),
            "model_file_exists": model_exists,
        },
        "training": {
            "training_records": (
                stage9_report.get("training_records")
                if stage9_report else None
            ),
            "ranking_groups": (
                stage9_report.get("ranking_groups")
                if stage9_report else None
            ),
            "features_used": (
                stage9_report.get("features_used")
                if stage9_report else None
            ),
            "clinical_ground_truth_available": False,
        },
        "evaluation": {
            "evaluation_type": evaluation_type,
            "independent_validation_performed": False,
            "clinical_ground_truth_available": False,
            "group_metrics": evaluation.get(
                "group_metrics", []
            ),
        },
        "final_rankings": {
            "total_records": int(len(rankings)),
            "cancer_groups": cancer_summary,
        },
        "biological_evidence_integration": {
            "evidence_file_available": evidence_available,
            "matching_status": evidence_status,
            "matched_prediction_records": int(
                evidence_matches or 0
            ),
            "interpretation": (
                "Evidence matching was not successful in Stage 11. "
                "The final ranking outputs should not be described "
                "as successfully integrated with biological "
                "evidence until this is resolved."
            ),
        },
        "stage_status": stage_status,
        "scientific_limitations": limitations,
        "claims_not_established": [
            "Clinical efficacy",
            "Clinical safety",
            "Experimental bispecific antibody compatibility",
            "Independent model generalization",
            "Validated individual-cell ranking",
        ],
        "output_directory": str(OUTPUT),
    }

    save_json(
        final_report,
        OUTPUT / "BSPAI_final_project_report.json"
    )

    print("\n10. Creating readable project summary...")

    lines = [
        "BiSpec Pairwise AI (BSPAI)",
        "FINAL PROJECT SUMMARY",
        "=" * 60,
        "",
        "PROJECT OBJECTIVE",
        (
            "Prioritize candidate bispecific antibody target pairs "
            "using biological evidence and an XGBoost pairwise "
            "ranking model."
        ),
        "",
        "MACHINE LEARNING MODEL",
        "Algorithm: XGBoost XGBRanker",
        "Objective: rank:pairwise",
        "Training records: 408",
        "Ranking groups: 3",
        "Model features: 15",
        "Independent validation: Not performed",
        "Clinical ground-truth labels: Not available",
        "",
        "FINAL CANCER-SPECIFIC RANKINGS",
    ]

    for item in cancer_summary:
        lines.append(
            f"{item['cancer']}: "
            f"{item['candidate_pairs']} pairs; "
            f"top pair: {item['top_ranked_pair']}"
        )

    lines.extend([
        "",
        "BIOLOGICAL EVIDENCE INTEGRATION",
        f"Evidence file available: {evidence_available}",
        f"Matching status: {evidence_status}",
        f"Matched records: {evidence_matches}",
        "",
        "SCIENTIFIC LIMITATIONS",
    ])

    for number, limitation in enumerate(limitations, start=1):
        lines.append(f"{number}. {limitation}")

    lines.extend([
        "",
        "FINAL INTERPRETATION",
        (
            "The XGBoost pairwise ranking model was trained "
            "successfully and generated cancer-specific target-pair "
            "rankings. The results are research prioritization "
            "outputs based on weak evidence-derived labels. "
            "They are not clinically validated or experimentally "
            "confirmed bispecific antibody candidates."
        ),
        "",
    ])

    with open(
        OUTPUT / "BSPAI_final_project_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("\n".join(lines))

    print("\n11. Creating final output inventory...")

    output_inventory = []

    for path in sorted(OUTPUT.iterdir()):
        if path.is_file():
            output_inventory.append({
                "file": path.name,
                "size_bytes": path.stat().st_size,
            })

    pd.DataFrame(output_inventory).to_csv(
        OUTPUT / "stage12_output_inventory.csv",
        index=False
    )

    print("\nSTAGE 12 COMPLETED")
    print("=" * 70)
    print(f"Final ranking records: {len(rankings)}")
    print(f"Cancer groups: {len(cancer_summary)}")
    print(f"Model file available: {model_exists}")
    print("Independent validation: NOT PERFORMED")
    print("Clinical ground truth: NOT AVAILABLE")
    print(f"Output directory: {OUTPUT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
