from pathlib import Path
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "raw"
    / "GSE156625_HCCscanpyobj.h5ad"
)

OUTPUT_DIR = ROOT / "results" / "preprocessing"

REPORT_FILE = (
    OUTPUT_DIR / "liver_cancer_complete_preprocessing_report.json"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# Limit sampled rows and columns to avoid loading large matrices.
N_SAMPLE_CELLS = 200
N_SAMPLE_GENES = 500


# ============================================================
# GENERAL HELPERS
# ============================================================

def json_safe(value):
    """Convert common NumPy/Pandas values into JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if np.isfinite(value) else None

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if pd.isna(value):
        return None

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def get_representative_indices(length, maximum, seed=RANDOM_SEED):
    """Select representative indices without reading the full matrix."""

    if length <= maximum:
        return np.arange(length, dtype=int)

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        length,
        size=maximum,
        replace=False
    )

    return np.sort(indices)


def extract_matrix_sample(matrix, row_indices, col_indices):
    """
    Extract a small matrix sample using two-stage indexing.
    Supports dense and sparse matrices, including backed sparse data.
    """

    sample = matrix[row_indices, :]
    sample = sample[:, col_indices]

    # Handle AnnData backed sparse objects if supported.
    if hasattr(sample, "to_memory"):
        sample = sample.to_memory()

    if sparse.issparse(sample):
        sample = sample.toarray()

    return np.asarray(sample, dtype=np.float64)


# ============================================================
# STAGE 1: DATASET VALIDATION
# ============================================================

def stage_1_dataset_validation(adata):
    print("\n[1/8] Dataset validation")

    result = {
        "cells": int(adata.n_obs),
        "features_in_X": int(adata.n_vars),
        "raw_available": adata.raw is not None,
        "observation_metadata_columns": int(
            len(adata.obs.columns)
        ),
        "gene_metadata_columns": int(
            len(adata.var.columns)
        ),
        "observation_names_unique": bool(
            adata.obs_names.is_unique
        ),
        "gene_names_unique": bool(
            adata.var_names.is_unique
        ),
        "observation_names_missing": int(
            adata.obs_names.isna().sum()
        ),
        "gene_names_missing": int(
            adata.var_names.isna().sum()
        ),
    }

    if adata.raw is not None:
        result["features_in_raw_X"] = int(
            adata.raw.n_vars
        )
    else:
        result["features_in_raw_X"] = None

    print(f"  Cells: {adata.n_obs:,}")
    print(f"  Features in X: {adata.n_vars:,}")
    print(f"  raw.X available: {adata.raw is not None}")

    return result


# ============================================================
# STAGE 2: EXPRESSION MATRIX VERIFICATION
# ============================================================

def inspect_expression_matrix(matrix, matrix_name):
    print(f"  Sampling {matrix_name}...")

    n_rows, n_cols = matrix.shape

    row_indices = get_representative_indices(
        n_rows,
        N_SAMPLE_CELLS
    )

    col_indices = get_representative_indices(
        n_cols,
        N_SAMPLE_GENES,
        seed=RANDOM_SEED + 1
    )

    sample = extract_matrix_sample(
        matrix,
        row_indices,
        col_indices
    )

    total = int(sample.size)
    finite_mask = np.isfinite(sample)
    finite_values = sample[finite_mask]

    result = {
        "shape": [int(n_rows), int(n_cols)],
        "sample_shape": [
            int(sample.shape[0]),
            int(sample.shape[1])
        ],
        "sample_size": total,
        "finite_values": int(finite_values.size),
        "non_finite_values": int(
            total - finite_values.size
        )
    }

    if finite_values.size == 0:
        result["status"] = "No finite values in sample"
        return result

    result.update({
        "minimum": float(finite_values.min()),
        "maximum": float(finite_values.max()),
        "mean": float(finite_values.mean()),
        "negative_values": int(
            np.sum(finite_values < 0)
        ),
        "zero_fraction": float(
            np.mean(finite_values == 0)
        ),
        "nonzero_fraction": float(
            np.mean(finite_values != 0)
        ),
        "integer_like_fraction": float(
            np.mean(
                np.isclose(
                    finite_values,
                    np.round(finite_values),
                    atol=1e-6
                )
            )
        )
    })

    return result


def stage_2_matrix_verification(adata):
    print("\n[2/8] Expression matrix verification")

    result = {
        "X": inspect_expression_matrix(
            adata.X,
            "X"
        )
    }

    if adata.raw is not None:
        result["raw.X"] = inspect_expression_matrix(
            adata.raw.X,
            "raw.X"
        )
    else:
        result["raw.X"] = None

    print("  Matrix sampling completed.")

    return result


# ============================================================
# STAGE 3: GENE IDENTIFIER INSPECTION
# ============================================================

def stage_3_gene_identifier_inspection(adata):
    print("\n[3/8] Gene identifier inspection")

    names = pd.Index(adata.var_names.astype(str))

    result = {
        "gene_identifier_source": "var_names",
        "number_of_features": int(len(names)),
        "unique_identifiers": int(names.nunique()),
        "duplicate_identifiers": int(
            names.duplicated().sum()
        ),
        "empty_identifiers": int(
            (names.str.strip() == "").sum()
        ),
        "example_identifiers": names[:15].tolist(),
        "variable_metadata_columns": [
            str(c) for c in adata.var.columns
        ],
        "candidate_identifier_columns": []
    }

    candidate_names = {
        "gene_id",
        "gene_ids",
        "gene_symbol",
        "gene_symbols",
        "symbol",
        "ensembl",
        "ensembl_id",
        "feature_name",
        "feature_id"
    }

    for column in adata.var.columns:
        normalized = str(column).strip().lower()

        if normalized in candidate_names:
            series = adata.var[column]

            result["candidate_identifier_columns"].append({
                "column": str(column),
                "dtype": str(series.dtype),
                "missing_values": int(series.isna().sum()),
                "examples": [
                    str(x) for x in series.head(10).tolist()
                ]
            })

    print(
        f"  Duplicate gene identifiers: "
        f"{result['duplicate_identifiers']}"
    )

    return result


# ============================================================
# STAGE 4: CELL QUALITY CONTROL
# ============================================================

def stage_4_cell_quality_control(adata):
    print("\n[4/8] Cell quality-control inspection")

    result = {
        "available_qc_columns": [],
        "column_statistics": {},
        "possible_qc_columns": []
    }

    candidate_terms = [
        "n_genes",
        "n_counts",
        "total_counts",
        "percent_mito",
        "pct_counts",
        "mito",
        "quality",
        "qc"
    ]

    for column in adata.obs.columns:
        name = str(column)
        normalized = name.lower()

        if any(term in normalized for term in candidate_terms):
            result["available_qc_columns"].append(name)

            series = adata.obs[column]

            if pd.api.types.is_numeric_dtype(series):
                values = pd.to_numeric(
                    series,
                    errors="coerce"
                )

                valid = values.dropna()

                if len(valid) > 0:
                    result["column_statistics"][name] = {
                        "non_missing": int(len(valid)),
                        "missing": int(values.isna().sum()),
                        "minimum": float(valid.min()),
                        "median": float(valid.median()),
                        "maximum": float(valid.max())
                    }

            result["possible_qc_columns"].append(name)

    print(
        "  Potential QC columns:",
        result["available_qc_columns"]
    )

    return result


# ============================================================
# STAGE 5: GENE QUALITY CONTROL
# ============================================================

def stage_5_gene_quality_control(adata):
    print("\n[5/8] Gene quality-control inspection")

    row_indices = get_representative_indices(
        adata.n_obs,
        N_SAMPLE_CELLS,
        seed=RANDOM_SEED + 2
    )

    col_indices = get_representative_indices(
        adata.n_vars,
        N_SAMPLE_GENES,
        seed=RANDOM_SEED + 3
    )

    sample = extract_matrix_sample(
        adata.X,
        row_indices,
        col_indices
    )

    finite_mask = np.isfinite(sample)

    # Estimate gene detection within the sampled cells.
    finite_sample = np.where(
        finite_mask,
        sample,
        np.nan
    )

    detected_per_gene = np.sum(
        (finite_sample > 0) & finite_mask,
        axis=0
    )

    valid_per_gene = np.sum(
        finite_mask,
        axis=0
    )

    detection_fraction = np.divide(
        detected_per_gene,
        valid_per_gene,
        out=np.zeros_like(
            detected_per_gene,
            dtype=float
        ),
        where=valid_per_gene > 0
    )

    result = {
        "method": "Representative sample of X",
        "sampled_cells": int(len(row_indices)),
        "sampled_genes": int(len(col_indices)),
        "genes_detected_in_at_least_one_sampled_cell": int(
            np.sum(detected_per_gene > 0)
        ),
        "genes_not_detected_in_sample": int(
            np.sum(detected_per_gene == 0)
        ),
        "mean_detection_fraction": float(
            detection_fraction.mean()
        ),
        "median_detection_fraction": float(
            np.median(detection_fraction)
        ),
        "note": (
            "These are sample-based estimates, not full-dataset "
            "gene QC statistics. No genes were removed."
        )
    }

    print("  Sample-based gene detection inspection completed.")

    return result


# ============================================================
# STAGE 6: METADATA INSPECTION
# ============================================================

def stage_6_metadata_inspection(adata):
    print("\n[6/8] Metadata inspection")

    result = {
        "observation_columns": [
            str(c) for c in adata.obs.columns
        ],
        "variable_columns": [
            str(c) for c in adata.var.columns
        ],
        "unstructured_keys": [
            str(k) for k in adata.uns.keys()
        ],
        "selected_metadata_summaries": {}
    }

    candidate_columns = [
        "NormalvsTumor",
        "patient_id",
        "patientno",
        "patient_tumorsection",
        "ViralvsNonViral",
        "louvain"
    ]

    for column in candidate_columns:
        if column not in adata.obs.columns:
            continue

        series = adata.obs[column]

        counts = series.value_counts(
            dropna=False
        ).head(30)

        result["selected_metadata_summaries"][column] = {
            "unique_values": int(series.nunique(dropna=True)),
            "missing_values": int(series.isna().sum()),
            "value_counts": {
                str(key): int(value)
                for key, value in counts.items()
            }
        }

    print("  Metadata inspection completed.")

    return result


# ============================================================
# STAGE 7: NORMALIZATION READINESS
# ============================================================

def stage_7_normalization_readiness(matrix_results):
    print("\n[7/8] Normalization readiness assessment")

    result = {
        "normalization_performed": False,
        "filtering_performed": False,
        "decision": "Further investigation required",
        "checks": [],
        "reason": (
            "Numerical samples alone cannot prove whether a matrix "
            "contains raw counts, normalized expression, or "
            "transformed expression."
        )
    }

    for matrix_name, stats in matrix_results.items():

        if stats is None:
            continue

        if "integer_like_fraction" not in stats:
            continue

        result["checks"].append({
            "matrix": matrix_name,
            "integer_like_fraction": stats[
                "integer_like_fraction"
            ],
            "negative_values_in_sample": stats[
                "negative_values"
            ],
            "interpretation": (
                "Numerical characteristics are preliminary. "
                "Consult source documentation before choosing "
                "a normalization method."
            )
        })

    result["recommended_next_steps"] = [
        "Review the original study's data-processing methods.",
        "Determine the provenance of X and raw.X.",
        "Check whether raw counts are available.",
        "Choose a normalization strategy only after provenance "
        "has been established."
    ]

    print("  No normalization or filtering will be performed.")

    return result


# ============================================================
# STAGE 8: OUTPUT VALIDATION
# ============================================================

def stage_8_output_validation(report):
    print("\n[8/8] Output validation")

    required_sections = [
        "dataset_validation",
        "matrix_verification",
        "gene_identifier_inspection",
        "cell_quality_control",
        "gene_quality_control",
        "metadata_inspection",
        "normalization_readiness"
    ]

    missing_sections = [
        section
        for section in required_sections
        if section not in report
    ]

    result = {
        "required_sections_present": (
            len(missing_sections) == 0
        ),
        "missing_sections": missing_sections,
        "original_dataset_modified": False,
        "output_report": str(REPORT_FILE)
    }

    print(
        "  All required sections present:",
        result["required_sections_present"]
    )

    return result


# ============================================================
# MAIN ORCHESTRATOR
# ============================================================

def main():

    print("=" * 70)
    print("LIVER CANCER COMPLETE PREPROCESSING ANALYSIS")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found:\n{INPUT_FILE}"
        )

    report = {
        "project": "BiSpec Pairwise AI",
        "dataset": "Liver cancer / HCC",
        "input_file": str(INPUT_FILE),
        "input_modified": False,
        "stages_completed": [],
        "warnings": [
            (
                "This program performs inspection and validation only. "
                "It does not normalize, filter, or rewrite expression data."
            )
        ]
    }

    adata = None

    try:

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=FutureWarning
            )

            adata = ad.read_h5ad(
                INPUT_FILE,
                backed="r"
            )

        # Stage 1
        report["dataset_validation"] = (
            stage_1_dataset_validation(adata)
        )
        report["stages_completed"].append(
            "Dataset validation"
        )

        # Stage 2
        report["matrix_verification"] = (
            stage_2_matrix_verification(adata)
        )
        report["stages_completed"].append(
            "Expression matrix verification"
        )

        # Stage 3
        report["gene_identifier_inspection"] = (
            stage_3_gene_identifier_inspection(adata)
        )
        report["stages_completed"].append(
            "Gene identifier inspection"
        )

        # Stage 4
        report["cell_quality_control"] = (
            stage_4_cell_quality_control(adata)
        )
        report["stages_completed"].append(
            "Cell quality-control inspection"
        )

        # Stage 5
        report["gene_quality_control"] = (
            stage_5_gene_quality_control(adata)
        )
        report["stages_completed"].append(
            "Gene quality-control inspection"
        )

        # Stage 6
        report["metadata_inspection"] = (
            stage_6_metadata_inspection(adata)
        )
        report["stages_completed"].append(
            "Metadata inspection"
        )

        # Stage 7
        report["normalization_readiness"] = (
            stage_7_normalization_readiness(
                report["matrix_verification"]
            )
        )
        report["stages_completed"].append(
            "Normalization readiness assessment"
        )

        # Stage 8
        report["output_validation"] = (
            stage_8_output_validation(report)
        )
        report["stages_completed"].append(
            "Output validation"
        )

        # Save one combined report.
        with open(
            REPORT_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                json_safe(report),
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n" + "=" * 70)
        print("ANALYSIS COMPLETED")
        print("=" * 70)

        print(
            f"Stages completed: "
            f"{len(report['stages_completed'])}"
        )

        print("\nReport saved to:")
        print(REPORT_FILE)

        print("\nOriginal dataset remains unchanged.")

    finally:

        if adata is not None:
            adata.file.close()


if __name__ == "__main__":
    main()