from pathlib import Path
import pandas as pd
import numpy as np
import json
from datetime import datetime

# ============================================================
# BSPAI - STAGE 6: COMPLETE FEATURE ENGINEERING
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "results" / "ml_pipeline"
    / "stage5" / "pair_features.csv"
)

OUTPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage6"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def get_numeric(df, column):
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def add_feature(df, name, values):
    df[name] = values


# ============================================================
# 1. LOAD STAGE 5 DATA
# ============================================================

print("\n==========================================")
print("BSPAI STAGE 6: FEATURE ENGINEERING")
print("==========================================")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Stage 5 output not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE, low_memory=False)

required = ["cancer", "target_A", "target_B", "pair_id"]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Required columns missing: {missing}")

print("Input records:", len(df))
print("Input features:", len(df.columns))


# ============================================================
# 2. CONVERT SOURCE FEATURES TO NUMERIC
# ============================================================

source_features = [
    "double_positive_pct",
    "A_only_pct",
    "B_only_pct",
    "neither_pct",
    "jaccard_coexpression",
    "a_mean_log1p_expression",
    "b_mean_log1p_expression",
    "a_mean_pct_cells_expressing",
    "b_mean_pct_cells_expressing",
    "string_score",
    "a_enrichment_term_count",
    "b_enrichment_term_count",
    "a_normal_max_normal_tissue_nTPM",
    "b_normal_max_normal_tissue_nTPM",
    "a_normal_median_normal_tissue_nTPM",
    "b_normal_median_normal_tissue_nTPM",
    "a_normal_ihc_records",
    "b_normal_ihc_records",
    "n_cells",
]

for col in source_features:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")


# ============================================================
# 3. EXPRESSION FEATURE ENGINEERING
# ============================================================

a_expr = get_numeric(df, "a_mean_log1p_expression")
b_expr = get_numeric(df, "b_mean_log1p_expression")

add_feature(
    df,
    "pair_mean_expression",
    (a_expr + b_expr) / 2
)

add_feature(
    df,
    "pair_min_expression",
    pd.concat([a_expr, b_expr], axis=1).min(axis=1)
)

add_feature(
    df,
    "pair_max_expression",
    pd.concat([a_expr, b_expr], axis=1).max(axis=1)
)

add_feature(
    df,
    "pair_expression_difference",
    (a_expr - b_expr).abs()
)

add_feature(
    df,
    "pair_expression_product",
    a_expr * b_expr
)

a_detect = get_numeric(
    df, "a_mean_pct_cells_expressing"
)

b_detect = get_numeric(
    df, "b_mean_pct_cells_expressing"
)

add_feature(
    df,
    "pair_mean_detection",
    (a_detect + b_detect) / 2
)

add_feature(
    df,
    "pair_min_detection",
    pd.concat([a_detect, b_detect], axis=1).min(axis=1)
)

add_feature(
    df,
    "pair_detection_difference",
    (a_detect - b_detect).abs()
)


# ============================================================
# 4. CO-EXPRESSION FEATURE ENGINEERING
# ============================================================

double_positive = get_numeric(
    df, "double_positive_pct"
)

jaccard = get_numeric(
    df, "jaccard_coexpression"
)

a_only = get_numeric(df, "A_only_pct")
b_only = get_numeric(df, "B_only_pct")

add_feature(
    df,
    "pair_coexpression_mean",
    (double_positive + jaccard) / 2
)

add_feature(
    df,
    "pair_single_positive_difference",
    (a_only - b_only).abs()
)

add_feature(
    df,
    "pair_coexpression_product",
    double_positive * jaccard
)


# ============================================================
# 5. STRING PROTEIN ASSOCIATION FEATURES
# ============================================================

string_score = get_numeric(df, "string_score")

add_feature(
    df,
    "string_score_available",
    string_score.notna().astype(int)
)

add_feature(
    df,
    "string_score_normalized",
    string_score / 1000
)


# ============================================================
# 6. PATHWAY EVIDENCE FEATURES
# ============================================================

a_pathway = get_numeric(
    df, "a_enrichment_term_count"
)

b_pathway = get_numeric(
    df, "b_enrichment_term_count"
)

add_feature(
    df,
    "pair_pathway_term_count",
    a_pathway.fillna(0) + b_pathway.fillna(0)
)

add_feature(
    df,
    "pair_pathway_mean",
    (a_pathway + b_pathway) / 2
)

add_feature(
    df,
    "pair_pathway_difference",
    (a_pathway - b_pathway).abs()
)

add_feature(
    df,
    "pathway_evidence_available",
    (a_pathway.notna() & b_pathway.notna()).astype(int)
)


# ============================================================
# 7. NORMAL-TISSUE EXPRESSION FEATURES
# ============================================================

a_normal = get_numeric(
    df, "a_normal_max_normal_tissue_nTPM"
)

b_normal = get_numeric(
    df, "b_normal_max_normal_tissue_nTPM"
)

add_feature(
    df,
    "pair_normal_max_expression",
    pd.concat([a_normal, b_normal], axis=1).max(axis=1)
)

add_feature(
    df,
    "pair_normal_mean_expression",
    (a_normal + b_normal) / 2
)

add_feature(
    df,
    "pair_normal_expression_difference",
    (a_normal - b_normal).abs()
)

add_feature(
    df,
    "normal_expression_evidence_available",
    (a_normal.notna() & b_normal.notna()).astype(int)
)

a_ihc = get_numeric(df, "a_normal_ihc_records")
b_ihc = get_numeric(df, "b_normal_ihc_records")

add_feature(
    df,
    "pair_normal_ihc_record_count",
    a_ihc.fillna(0) + b_ihc.fillna(0)
)


# ============================================================
# 8. FEATURE SELECTION
# ============================================================

engineered_features = [
    "pair_mean_expression",
    "pair_min_expression",
    "pair_max_expression",
    "pair_expression_difference",
    "pair_expression_product",
    "pair_mean_detection",
    "pair_min_detection",
    "pair_detection_difference",
    "pair_coexpression_mean",
    "pair_single_positive_difference",
    "pair_coexpression_product",
    "string_score",
    "string_score_available",
    "string_score_normalized",
    "pair_pathway_term_count",
    "pair_pathway_mean",
    "pair_pathway_difference",
    "pathway_evidence_available",
    "pair_normal_max_expression",
    "pair_normal_mean_expression",
    "pair_normal_expression_difference",
    "normal_expression_evidence_available",
    "pair_normal_ihc_record_count",
]

feature_columns = [
    c for c in engineered_features
    if c in df.columns
]

metadata_columns = [
    "cancer",
    "target_A",
    "target_B",
    "pair_id",
]

feature_matrix = df[
    metadata_columns + feature_columns
].copy()

# Keep unknown values as NaN.
# Do not silently replace missing evidence with zero.

feature_matrix.to_csv(
    OUTPUT_DIR / "features.csv",
    index=False
)


# ============================================================
# 9. FEATURE QUALITY REPORT
# ============================================================

quality = {}

for col in feature_columns:
    values = pd.to_numeric(
        feature_matrix[col], errors="coerce"
    )

    quality[col] = {
        "missing_count": int(values.isna().sum()),
        "missing_percentage": round(
            float(values.isna().mean() * 100), 3
        ),
        "unique_values": int(values.nunique()),
        "mean": (
            float(values.mean())
            if values.notna().any() else None
        ),
        "std": (
            float(values.std())
            if values.notna().any() else None
        ),
        "minimum": (
            float(values.min())
            if values.notna().any() else None
        ),
        "maximum": (
            float(values.max())
            if values.notna().any() else None
        ),
    }

quality_df = pd.DataFrame.from_dict(
    quality, orient="index"
)

quality_df.index.name = "feature"

quality_df.to_csv(
    OUTPUT_DIR / "feature_quality.csv"
)


# ============================================================
# 10. CORRELATION ANALYSIS
# ============================================================

numeric_matrix = feature_matrix[
    feature_columns
].select_dtypes(include=[np.number])

correlation = numeric_matrix.corr(
    method="pearson",
    min_periods=3
)

correlation.to_csv(
    OUTPUT_DIR / "feature_correlations.csv"
)


# ============================================================
# 11. FINAL FEATURE VALIDATION
# ============================================================

duplicate_count = int(
    feature_matrix.duplicated(
        subset=["cancer", "target_A", "target_B"]
    ).sum()
)

constant_features = [
    col for col in feature_columns
    if feature_matrix[col].nunique(dropna=True) <= 1
]

report = {
    "project": "BiSpec Pairwise AI",
    "stage": 6,
    "stage_name": "Feature Engineering",
    "execution_time": datetime.now().isoformat(),

    "input_file": str(INPUT_FILE),

    "total_records": int(len(feature_matrix)),
    "cancer_contexts": sorted(
        feature_matrix["cancer"].dropna().unique().tolist()
    ),

    "engineered_feature_count": len(feature_columns),
    "engineered_features": feature_columns,

    "duplicate_pair_records": duplicate_count,
    "constant_features": constant_features,

    "missing_value_policy": (
        "Unknown evidence values are retained as missing. "
        "No unsupported zero imputation is performed."
    ),

    "correlation_file": "feature_correlations.csv",

    "training_labels_created": False,

    "limitations": [
        "Engineered features are not clinical relevance labels.",
        "Expression features are based on RNA-level measurements.",
        "STRING scores represent functional associations, "
        "not necessarily direct physical interactions.",
        "Normal tissue expression is not a validated safety score.",
        "Feature correlations do not establish biological causation."
    ]
}

save_json(
    report,
    OUTPUT_DIR / "report.json"
)


# ============================================================
# 12. FINISH
# ============================================================

print("\n==========================================")
print("STAGE 6 COMPLETED")
print("==========================================")

print("Total pair records:", len(feature_matrix))
print("Engineered features:", len(feature_columns))
print("Duplicate pair records:", duplicate_count)
print("Constant features:", len(constant_features))

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print(" -", file.name)

print("\nSTAGE 6 FINISHED")