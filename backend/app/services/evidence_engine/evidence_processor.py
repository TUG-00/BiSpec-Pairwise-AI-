from pathlib import Path
import json
import math

import pandas as pd


ROOT = Path(__file__).resolve().parents[4]

BASE = ROOT / "results" / "biological_evidence"

NORMAL_FILE = (
    BASE / "normal_tissue_safety"
    / "normal_tissue_target_evidence_summary.csv"
)

PAIR_FILE = (
    BASE / "integrated_pair_evidence"
    / "cancer_specific_integrated_pair_evidence.csv"
)

GTEX_FILE = (
    BASE / "normal_tissue_safety"
    / "gtex_normal_tissue_rna_expression.csv"
)

HPA_FILE = (
    BASE / "normal_tissue_safety"
    / "hpa_normal_tissue_protein_ihc.csv"
)

CANCER_FILES = {
    "breast": BASE / "cancer_context"
    / "breast_candidate_expression_by_cell_context.csv",

    "colorectal": BASE / "cancer_context"
    / "colorectal_candidate_expression_primary_metastasis.csv",

    "liver": BASE / "cancer_context"
    / "liver_candidate_expression_by_T_N_label.csv",
}

OUTPUT_DIR = ROOT / "results" / "biological_evidence" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean(value):
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def load_csv(path):
    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def load_evidence():
    return {
        "normal": load_csv(NORMAL_FILE),
        "pairs": load_csv(PAIR_FILE),
        "gtex": load_csv(GTEX_FILE),
        "hpa": load_csv(HPA_FILE),
        "cancer": {
            name: load_csv(path)
            for name, path in CANCER_FILES.items()
        },
    }


def calculate_normal_tissue_index(gene, evidence):
    """
    Preliminary normal-tissue expression concern index.

    This is a transparent research heuristic, NOT a validated
    clinical safety score.

    It uses maximum normal-tissue nTPM as the primary signal.
    """

    normal = evidence["normal"]

    if normal.empty or "gene" not in normal.columns:
        return {
            "available": False,
            "score": None,
            "reason": "Normal-tissue summary unavailable",
        }

    rows = normal[
        normal["gene"].astype(str).str.upper() == gene.upper()
    ]

    if rows.empty:
        return {
            "available": False,
            "score": None,
            "reason": "No normal-tissue summary for target",
        }

    row = rows.iloc[0]

    maximum = clean(row.get("max_normal_tissue_nTPM"))

    if maximum is None:
        return {
            "available": False,
            "score": None,
            "reason": "Maximum normal-tissue expression missing",
        }

    # Lower index = greater observed expression concern.
    # Log scaling prevents a few high-expression tissues from
    # overwhelming the entire scale.

    score = 5 * (
        1 - math.log1p(max(0, float(maximum)))
        / math.log1p(200)
    )

    score = max(0.0, min(5.0, score))

    return {
        "available": True,
        "score": round(score, 2),
        "maximum_normal_tissue_nTPM": float(maximum),
        "median_normal_tissue_nTPM": clean(
            row.get("median_normal_tissue_nTPM")
        ),
        "tissues_with_rna_data": clean(
            row.get("tissues_with_rna_data")
        ),
        "tissues_at_nTPM_ge_1": clean(
            row.get("tissues_at_nTPM_ge_1")
        ),
        "ihc_records": clean(row.get("ihc_records")),
        "interpretation": (
            "Preliminary expression-based concern index. "
            "Not a validated safety assessment. "
            "RNA expression and IHC do not establish "
            "surface accessibility or clinical safety."
        ),
    }


def calculate_target_activity(gene, cancer, evidence):
    cancer_data = evidence["cancer"].get(cancer)

    if cancer_data is None or cancer_data.empty:
        return {
            "available": False,
            "activity": None,
            "reason": "Cancer expression dataset unavailable",
        }

    rows = cancer_data[
        cancer_data["gene"].astype(str).str.upper() == gene.upper()
    ].copy()

    if rows.empty:
        return {
            "available": False,
            "activity": None,
            "reason": "Target not found in cancer expression dataset",
        }

    # The liver dataset has provisional N/T labels.
    # Do not silently assume their biological meaning.

    if cancer == "liver":
        return {
            "available": False,
            "activity": None,
            "reason": (
                "Liver N/T metadata labels require source "
                "confirmation before tumour activity classification."
            ),
            "observations": rows.to_dict(orient="records"),
        }

    # For breast and colorectal, aggregate observed cancer
    # cohort rows. These are descriptive, not clinical thresholds.

    expression = pd.to_numeric(
        rows["mean_log1p_expression"],
        errors="coerce"
    )

    detection = pd.to_numeric(
        rows["pct_cells_expressing"],
        errors="coerce"
    )

    valid = expression.notna() & detection.notna()

    if not valid.any():
        return {
            "available": False,
            "activity": None,
            "reason": "Expression measurements unavailable",
        }

    mean_expression = float(expression[valid].mean())
    mean_detection = float(detection[valid].mean())

    # Provisional descriptive categories.
    # These thresholds must be reviewed against the actual
    # distribution before scientific interpretation.

    if mean_detection >= 20 and mean_expression >= 0.25:
        activity = "High"
    elif mean_detection >= 5 and mean_expression >= 0.05:
        activity = "Moderate"
    else:
        activity = "Low"

    return {
        "available": True,
        "activity": activity,
        "mean_log1p_expression": round(mean_expression, 4),
        "mean_pct_cells_expressing": round(mean_detection, 2),
        "observations": len(rows),
        "interpretation": (
            "Descriptive cancer-cohort RNA expression category. "
            "Not proof of surface protein abundance or accessibility."
        ),
    }


def get_gene_evidence(gene, cancer, evidence):
    return {
        "gene": gene,
        "cancer": cancer,
        "normal_tissue": calculate_normal_tissue_index(
            gene, evidence
        ),
        "target_activity": calculate_target_activity(
            gene, cancer, evidence
        ),
    }


def get_pair_evidence(cancer, gene_a, gene_b, evidence):
    pairs = evidence["pairs"]

    if pairs.empty:
        return None

    rows = pairs[
        (pairs["cancer"].astype(str).str.lower() == cancer.lower())
        & (
            (
                pairs["gene_a"].astype(str).str.upper() == gene_a.upper()
            )
            & (
                pairs["gene_b"].astype(str).str.upper() == gene_b.upper()
            )
            |
            (
                pairs["gene_a"].astype(str).str.upper() == gene_b.upper()
            )
            & (
                pairs["gene_b"].astype(str).str.upper() == gene_a.upper()
            )
        )
    ]

    if rows.empty:
        return None

    records = rows.to_dict(orient="records")

    return [
        {
            key: clean(value)
            for key, value in record.items()
        }
        for record in records
    ]


def build_pair_record(cancer, gene_a, gene_b, evidence):
    gene_a_data = get_gene_evidence(gene_a, cancer, evidence)
    gene_b_data = get_gene_evidence(gene_b, cancer, evidence)

    pair_data = get_pair_evidence(
        cancer, gene_a, gene_b, evidence
    )

    normal_scores = [
        item["normal_tissue"]["score"]
        for item in [gene_a_data, gene_b_data]
        if item["normal_tissue"]["available"]
    ]

    # Conservative pair-level index: use the lower target index.
    pair_normal_index = (
        min(normal_scores)
        if len(normal_scores) == 2
        else None
    )

    activities = [
        item["target_activity"]["activity"]
        for item in [gene_a_data, gene_b_data]
        if item["target_activity"]["available"]
    ]

    return {
        "cancer": cancer,
        "pair_id": "__".join(sorted([gene_a, gene_b])),
        "target_a": gene_a_data,
        "target_b": gene_b_data,
        "pair_normal_tissue_index": (
            round(pair_normal_index, 2)
            if pair_normal_index is not None
            else None
        ),
        "pair_normal_index_available": len(normal_scores) == 2,
        "target_activity_summary": activities,
        "pair_evidence": pair_data,
        "scientific_note": (
            "Descriptive research evidence only. "
            "Not a clinical efficacy, compatibility, or safety prediction."
        ),
    }


def process_all_pairs():
    evidence = load_evidence()

    ranking_path = (
        ROOT / "results" / "ml_pipeline"
        / "stage13" / "stage13_inference_rankings.csv"
    )

    rankings = load_csv(ranking_path)

    if rankings.empty:
        raise RuntimeError("Stage 13 ranking file is missing or empty.")

    records = []

    for _, row in rankings.iterrows():
        cancer = str(row["_inference_group"]).lower()

        genes = str(row["pair_id"]).split("__")

        if len(genes) != 2:
            continue

        record = build_pair_record(
            cancer,
            genes[0],
            genes[1],
            evidence
        )

        record["model_rank"] = clean(row.get("xgboost_rank"))
        record["model_percentile"] = None
        record["model_score_hidden"] = True

        records.append(record)

    output = OUTPUT_DIR / "pair_evidence_records.json"

    with open(output, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)

    print("Evidence processing complete.")
    print("Processed pairs:", len(records))
    print("Output:", output)

    return records


if __name__ == "__main__":
    process_all_pairs()