from pathlib import Path
import pandas as pd
import numpy as np
import json
from datetime import datetime

# ============================================================
# BSPAI - STAGE 7: PAIRWISE DATASET CONSTRUCTION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "results" / "ml_pipeline"
    / "stage6" / "features.csv"
)

LABEL_FILE = ROOT / "data" / "training" / "labels.csv"

OUTPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage7"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, default=str)


def numeric_features(df):
    metadata = {
        "cancer",
        "target_A",
        "target_B",
        "pair_id",
    }

    return [
        col for col in df.columns
        if col not in metadata
        and pd.api.types.is_numeric_dtype(df[col])
    ]


# ============================================================
# 1. LOAD STAGE 6 DATA
# ============================================================

print("\n==========================================")
print("BSPAI STAGE 7: PAIRWISE DATASET CONSTRUCTION")
print("==========================================")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Stage 6 output not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE, low_memory=False)

required = [
    "cancer",
    "target_A",
    "target_B",
    "pair_id",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(
        f"Required columns missing: {missing}"
    )

print("Input records:", len(df))


# ============================================================
# 2. VALIDATE PAIR IDENTITIES
# ============================================================

for col in ["cancer", "target_A", "target_B"]:
    df[col] = df[col].astype(str).str.strip()

df["target_A"] = df["target_A"].str.upper()
df["target_B"] = df["target_B"].str.upper()

invalid_pairs = df[
    (df["target_A"] == "")
    | (df["target_B"] == "")
    | (df["target_A"] == df["target_B"])
    | (df["cancer"] == "")
].copy()

valid = df.drop(invalid_pairs.index).copy()

# Pair identity must be independent of target order.
valid["target_A"] = valid[
    ["target_A", "target_B"]
].min(axis=1)

valid["target_B"] = valid[
    ["target_A", "target_B"]
].max(axis=1)

valid["pair_id"] = (
    valid["cancer"]
    + "::"
    + valid["target_A"]
    + "::"
    + valid["target_B"]
)

# ============================================================
# 3. DUPLICATE PAIR CHECK
# ============================================================

duplicate_count = int(
    valid.duplicated(
        subset=["cancer", "target_A", "target_B"]
    ).sum()
)

if duplicate_count:
    raise ValueError(
        "Duplicate cancer-specific pair records found. "
        "Resolve duplicates before continuing."
    )

print("Valid pair records:", len(valid))
print("Duplicate pairs:", duplicate_count)


# ============================================================
# 4. CANCER-SPECIFIC PAIR COVERAGE
# ============================================================

coverage = (
    valid.groupby("cancer")
    .agg(
        pair_records=("pair_id", "size"),
        unique_target_A=("target_A", "nunique"),
        unique_target_B=("target_B", "nunique"),
    )
    .reset_index()
)

coverage.to_csv(
    OUTPUT_DIR / "coverage.csv",
    index=False
)


# ============================================================
# 5. NUMERIC FEATURE IDENTIFICATION
# ============================================================

features = numeric_features(valid)

if not features:
    raise ValueError(
        "No numerical features available."
    )

for col in features:
    valid[col] = pd.to_numeric(
        valid[col], errors="coerce"
    )

print("Numerical features:", len(features))


# ============================================================
# 6. CONSTANT FEATURE DETECTION
# ============================================================

constant_features = [
    col for col in features
    if valid[col].nunique(dropna=True) <= 1
]

usable_features = [
    col for col in features
    if col not in constant_features
]

constant_report = pd.DataFrame({
    "feature": features,
    "unique_values": [
        int(valid[col].nunique(dropna=True))
        for col in features
    ],
    "constant": [
        col in constant_features
        for col in features
    ],
})

constant_report.to_csv(
    OUTPUT_DIR / "constant_features.csv",
    index=False
)


# ============================================================
# 7. MISSING VALUE AUDIT
# ============================================================

missing_report = pd.DataFrame({
    "feature": usable_features,
    "missing_count": [
        int(valid[col].isna().sum())
        for col in usable_features
    ],
    "missing_percentage": [
        float(valid[col].isna().mean() * 100)
        for col in usable_features
    ],
})

missing_report.to_csv(
    OUTPUT_DIR / "missing_values.csv",
    index=False
)


# ============================================================
# 8. FEATURE LEAKAGE AUDIT
# ============================================================

# Only biological input features are allowed here.
# Clinical labels, relevance scores and ranking outcomes
# must never be included as model input features.

forbidden_terms = [
    "relevance",
    "label",
    "rank",
    "outcome",
    "response",
    "clinical_success",
    "training_label",
]

leakage_candidates = [
    col for col in usable_features
    if any(
        term in col.lower()
        for term in forbidden_terms
    )
]

safe_features = [
    col for col in usable_features
    if col not in leakage_candidates
]


# ============================================================
# 9. PREPARE MODEL-COMPATIBLE DATA
# ============================================================

metadata = [
    "cancer",
    "target_A",
    "target_B",
    "pair_id",
]

model_dataset = valid[
    metadata + safe_features
].copy()

# Keep NaN values intact.
# Imputation must be learned only from training data later.

model_dataset.to_csv(
    OUTPUT_DIR / "dataset.csv",
    index=False
)


# ============================================================
# 10. CLINICAL LABEL AVAILABILITY AUDIT
# ============================================================

label_report = {
    "label_file_found": LABEL_FILE.exists(),
    "labels_available": False,
    "valid_label_structure": False,
    "training_ready": False,
    "reason": "",
}

if LABEL_FILE.exists():

    labels = pd.read_csv(
        LABEL_FILE,
        low_memory=False
    )

    required_labels = [
        "cancer",
        "gene_a",
        "gene_b",
        "relevance",
        "source",
        "label_reason",
    ]

    missing_label_columns = [
        col for col in required_labels
        if col not in labels.columns
    ]

    if not missing_label_columns:

        label_report["valid_label_structure"] = True
        label_report["label_rows"] = int(len(labels))

        label_report["reason"] = (
            "Label columns exist, but clinical provenance "
            "and scientific validity require verification."
        )

    else:

        label_report["reason"] = (
            "Missing required columns: "
            + ", ".join(missing_label_columns)
        )

else:

    label_report["reason"] = (
        "No clinical pairwise label file was found."
    )


# ============================================================
# 11. DATASET QUALITY REPORT
# ============================================================

report = {
    "project": "BiSpec Pairwise AI",
    "stage": 7,
    "stage_name": "Pairwise Dataset Construction",
    "execution_time": datetime.now().isoformat(),

    "input_file": str(INPUT_FILE),

    "input_records": int(len(df)),
    "valid_records": int(len(valid)),
    "invalid_records": int(len(invalid_pairs)),

    "cancer_contexts": sorted(
        valid["cancer"].unique().tolist()
    ),

    "pair_records": int(len(model_dataset)),

    "original_numeric_features": len(features),
    "constant_features": constant_features,
    "constant_feature_count": len(constant_features),

    "usable_features": safe_features,
    "usable_feature_count": len(safe_features),

    "leakage_candidates": leakage_candidates,

    "duplicate_pairs": duplicate_count,

    "missing_value_policy": (
        "Missing feature values are retained as NaN. "
        "No global imputation is performed."
    ),

    "label_audit": label_report,

    "supervised_training_ready": False,

    "limitations": [
        "No verified clinical relevance labels are established.",
        "Pairwise biological features do not establish "
        "clinical therapeutic success.",
        "Missing evidence is not equivalent to negative evidence.",
        "Model training and performance evaluation are not "
        "performed in Stage 7."
    ],
}

save_json(
    report,
    OUTPUT_DIR / "report.json"
)


# ============================================================
# 12. FINAL OUTPUT
# ============================================================

print("\n==========================================")
print("STAGE 7 COMPLETED")
print("==========================================")

print("Valid pair records:", len(model_dataset))
print("Cancer contexts:", valid["cancer"].nunique())

print("Original numerical features:", len(features))
print("Constant features:", len(constant_features))
print("Usable features:", len(safe_features))

print("Leakage candidates:", len(leakage_candidates))
print("Duplicate pairs:", duplicate_count)

print(
    "Clinical labels available:",
    label_report["labels_available"]
)

print("\nOutput folder:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print(" -", file.name)

print("\nSTAGE 7 FINISHED")