from pathlib import Path
import pandas as pd
import numpy as np
import json
from datetime import datetime

# ============================================================
# BSPAI - STAGE 5
# COMPLETE TRAINING DATA PREPARATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT
    / "results"
    / "biological_evidence"
    / "integrated_pair_evidence"
    / "cancer_specific_integrated_pair_evidence.csv"
)

OUTPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Optional verified clinical labels file.
LABEL_FILE = ROOT / "data" / "training" / "labels.csv"

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def clean_name(value):
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def find_column(df, candidates):
    lookup = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


# ============================================================
# STAGE 5.1 - INPUT DATA INSPECTION
# ============================================================

print("\n==========================================")
print("BSPAI STAGE 5: TRAINING DATA PREPARATION")
print("==========================================")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Integrated evidence file not found:\n{INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("\nInput file loaded.")
print("Rows:", len(df))
print("Columns:", len(df.columns))

required_columns = [
    "cancer",
    "gene_a",
    "gene_b",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )

# ============================================================
# STAGE 5.2 - DATA CLEANING
# ============================================================

df["cancer"] = df["cancer"].astype(str).str.strip()

df["gene_a"] = df["gene_a"].apply(clean_name)
df["gene_b"] = df["gene_b"].apply(clean_name)

# Remove invalid pair records.
df = df[
    (df["cancer"] != "")
    & (df["gene_a"] != "")
    & (df["gene_b"] != "")
    & (df["gene_a"] != df["gene_b"])
].copy()

# Canonicalize unordered pairs.
df["target_A"] = df[
    ["gene_a", "gene_b"]
].min(axis=1)

df["target_B"] = df[
    ["gene_a", "gene_b"]
].max(axis=1)

df["pair_id"] = (
    df["cancer"].astype(str)
    + "::"
    + df["target_A"]
    + "::"
    + df["target_B"]
)

print("\nData cleaning completed.")
print("Valid rows:", len(df))

# ============================================================
# STAGE 5.3 - CANDIDATE PAIR COVERAGE
# ============================================================

pair_summary = (
    df.groupby("cancer")
    .agg(
        total_records=("pair_id", "size"),
        unique_pairs=("pair_id", "nunique"),
        unique_targets=("target_A", "nunique"),
    )
    .reset_index()
)

pair_summary.to_csv(
    OUTPUT_DIR / "pair_coverage.csv",
    index=False
)

unique_pairs = (
    df[
        ["cancer", "target_A", "target_B", "pair_id"]
    ]
    .drop_duplicates()
    .sort_values(["cancer", "target_A", "target_B"])
)

unique_pairs.to_csv(
    OUTPUT_DIR / "candidate_pairs.csv",
    index=False
)

# ============================================================
# STAGE 5.4 - FEATURE AVAILABILITY INSPECTION
# ============================================================

candidate_features = [
    "double_positive_pct",
    "jaccard_coexpression",
    "A_only_pct",
    "B_only_pct",
    "a_mean_log1p_expression",
    "b_mean_log1p_expression",
    "a_mean_pct_cells_expressing",
    "b_mean_pct_cells_expressing",
    "string_score",
    "a_enrichment_term_count",
    "b_enrichment_term_count",
    "a_normal_max_normal_tissue_nTPM",
    "b_normal_max_normal_tissue_nTPM",
    "a_normal_ihc_records",
    "b_normal_ihc_records",
]

available_features = [
    col for col in candidate_features
    if col in df.columns
]

missing_features = [
    col for col in candidate_features
    if col not in df.columns
]

for col in available_features:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

feature_report = {}

for col in available_features:
    feature_report[col] = {
        "available": True,
        "missing_count": int(df[col].isna().sum()),
        "missing_percentage": round(
            float(df[col].isna().mean() * 100), 3
        ),
        "unique_values": int(df[col].nunique()),
    }

for col in missing_features:
    feature_report[col] = {
        "available": False,
        "reason": "Column not found in integrated evidence file"
    }

# ============================================================
# STAGE 5.5 - PAIR-LEVEL FEATURE AGGREGATION
# ============================================================

# Multiple rows can represent different cell-group contexts.
# Aggregate these into one descriptive record per cancer/pair.

aggregation = {}

for col in available_features:
    aggregation[col] = "mean"

if "n_cells" in df.columns:
    df["n_cells"] = pd.to_numeric(
        df["n_cells"], errors="coerce"
    )
    aggregation["n_cells"] = "max"

if "double_positive_cells" in df.columns:
    df["double_positive_cells"] = pd.to_numeric(
        df["double_positive_cells"], errors="coerce"
    )

pair_features = (
    df.groupby(
        ["cancer", "target_A", "target_B"],
        as_index=False
    )
    .agg(aggregation)
)

pair_features["pair_id"] = (
    pair_features["cancer"].astype(str)
    + "::"
    + pair_features["target_A"]
    + "::"
    + pair_features["target_B"]
)

pair_features.to_csv(
    OUTPUT_DIR / "pair_features.csv",
    index=False
)

# ============================================================
# STAGE 5.6 - DUPLICATE AND MISSING DATA CHECKS
# ============================================================

duplicate_pair_count = int(
    pair_features.duplicated(
        subset=["cancer", "target_A", "target_B"]
    ).sum()
)

missing_summary = (
    pair_features.isna()
    .sum()
    .reset_index()
)

missing_summary.columns = [
    "feature",
    "missing_count"
]

missing_summary["missing_percentage"] = (
    missing_summary["missing_count"]
    / max(len(pair_features), 1)
    * 100
)

missing_summary.to_csv(
    OUTPUT_DIR / "missing_values.csv",
    index=False
)

# ============================================================
# STAGE 5.7 - CLINICAL LABEL AUDIT
# ============================================================

label_report = {
    "label_file_found": False,
    "valid_label_structure": False,
    "training_ready": False,
    "reason": "",
    "label_rows": 0,
}

if LABEL_FILE.exists():

    labels = pd.read_csv(
        LABEL_FILE,
        low_memory=False
    )

    required_label_columns = [
        "cancer",
        "gene_a",
        "gene_b",
        "relevance",
        "source",
        "label_reason",
    ]

    label_report["label_file_found"] = True
    label_report["label_rows"] = int(len(labels))

    missing_label_columns = [
        col for col in required_label_columns
        if col not in labels.columns
    ]

    if not missing_label_columns:

        labels["gene_a"] = labels["gene_a"].apply(clean_name)
        labels["gene_b"] = labels["gene_b"].apply(clean_name)

        labels["relevance"] = pd.to_numeric(
            labels["relevance"],
            errors="coerce"
        )

        valid_labels = labels[
            labels["relevance"].notna()
            & labels["source"].notna()
            & labels["label_reason"].notna()
            & (labels["gene_a"] != "")
            & (labels["gene_b"] != "")
            & (labels["gene_a"] != labels["gene_b"])
        ].copy()

        label_report["valid_label_structure"] = True
        label_report["valid_label_rows"] = int(
            len(valid_labels)
        )

        label_report["distinct_relevance_values"] = (
            sorted(
                valid_labels["relevance"]
                .unique()
                .tolist()
            )
        )

        label_report["reason"] = (
            "Label structure is present. "
            "Scientific validity and provenance still require "
            "independent verification."
        )

        # Save audited labels only when structurally valid.
        valid_labels.to_csv(
            OUTPUT_DIR / "audited_labels.csv",
            index=False
        )

    else:
        label_report["reason"] = (
            "Required label columns missing: "
            + ", ".join(missing_label_columns)
        )

else:
    label_report["reason"] = (
        "No clinical training label file found. "
        "Current biological evidence is not a substitute "
        "for verified clinical relevance labels."
    )

# ============================================================
# STAGE 5.8 - TRAINING READINESS
# ============================================================

# Structural presence alone does not validate labels.
# Require external verification before model training.

training_ready = False

label_report["training_ready"] = training_ready

if not training_ready:
    label_report["training_status"] = "BLOCKED"
    label_report["training_block_reason"] = (
        "No independently verified clinical pairwise labels "
        "and evaluation design have been established."
    )

# ============================================================
# STAGE 5.9 - FINAL REPORT
# ============================================================

report = {
    "project": "BiSpec Pairwise AI",
    "stage": 5,
    "stage_name": "Training Data Preparation",
    "execution_time": datetime.now().isoformat(),

    "input_file": str(INPUT_FILE),
    "input_rows": int(len(df)),
    "input_columns": int(len(df.columns)),

    "cancer_contexts": sorted(
        df["cancer"].dropna().unique().tolist()
    ),

    "candidate_pair_records": int(len(pair_features)),
    "duplicate_pair_records": duplicate_pair_count,

    "feature_columns_available": available_features,
    "feature_columns_missing": missing_features,
    "feature_quality": feature_report,

    "label_audit": label_report,

    "training_readiness": (
        "READY" if training_ready else "BLOCKED"
    ),

    "important_limitations": [
        "Aggregated RNA co-expression does not prove "
        "protein co-localization or surface accessibility.",

        "STRING functional associations do not necessarily "
        "represent direct physical interactions.",

        "Normal tissue expression is not a validated safety score.",

        "Biological evidence is not equivalent to clinical "
        "pairwise training labels.",

        "No model performance or clinical efficacy is "
        "established by this stage."
    ]
}

save_json(
    report,
    OUTPUT_DIR / "report.json"
)

save_json(
    label_report,
    OUTPUT_DIR / "label_audit.json"
)

# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n==========================================")
print("STAGE 5 COMPLETED")
print("==========================================")

print("Cancer contexts:", len(report["cancer_contexts"]))
print("Unique cancer-pair records:", len(pair_features))
print("Available features:", len(available_features))
print("Missing feature columns:", len(missing_features))
print("Duplicate pair records:", duplicate_pair_count)

print(
    "Clinical labels found:",
    label_report["label_file_found"]
)

print(
    "Model training readiness:",
    report["training_readiness"]
)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print(" -", file.name)

print("\nSTAGE 5 FINISHED")