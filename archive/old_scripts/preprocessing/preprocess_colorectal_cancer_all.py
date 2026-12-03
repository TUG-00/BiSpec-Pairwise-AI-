from pathlib import Path
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "data" / "raw" / "colorectal_cancer.h5ad"
OUTPUT_DIR = ROOT / "results" / "preprocessing"
REPORT_FILE = OUTPUT_DIR / "colorectal_cancer_complete_preprocessing_report.json"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLE_CELLS = 200
N_SAMPLE_GENES = 500
RANDOM_SEED = 42


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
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
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    return str(value)


def representative_indices(length, maximum, seed=RANDOM_SEED):
    if length <= maximum:
        return np.arange(length, dtype=int)
    rng = np.random.default_rng(seed)
    random_indices = rng.choice(length, size=maximum, replace=False)
    indices = np.concatenate(
        [random_indices, np.array([0, length // 2, length - 1])]
    )
    return np.unique(indices)


def extract_sample(matrix, row_indices, col_indices):
    sample = matrix[row_indices, :]
    sample = sample[:, col_indices]
    if hasattr(sample, "to_memory"):
        sample = sample.to_memory()
    if sparse.issparse(sample):
        sample = sample.toarray()
    return np.asarray(sample, dtype=np.float64)


def inspect_matrix(matrix):
    n_rows, n_cols = matrix.shape
    rows = representative_indices(n_rows, N_SAMPLE_CELLS, RANDOM_SEED)
    cols = representative_indices(n_cols, N_SAMPLE_GENES, RANDOM_SEED + 1)
    sample = extract_sample(matrix, rows, cols)
    finite_mask = np.isfinite(sample)
    values = sample[finite_mask]

    result = {
        "shape": [int(n_rows), int(n_cols)],
        "sample_shape": [int(sample.shape[0]), int(sample.shape[1])],
        "sample_size": int(sample.size),
        "finite_values": int(values.size),
        "non_finite_values": int(sample.size - values.size),
        "sampling_method": (
            "Reproducible sample of up to 200 cells and 500 features, "
            "plus first, middle and last positions"
        ),
    }
    if values.size == 0:
        result["status"] = "No finite values in sample"
        return result

    result.update({
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "negative_values": int(np.sum(values < 0)),
        "zero_fraction": float(np.mean(values == 0)),
        "nonzero_fraction": float(np.mean(values != 0)),
        "integer_like_fraction": float(
            np.mean(np.isclose(values, np.round(values), atol=1e-6))
        ),
    })
    return result


def stage_1_dataset_validation(adata):
    print("\n[1/8] Dataset validation")
    result = {
        "cells": int(adata.n_obs),
        "features_in_X": int(adata.n_vars),
        "raw_available": adata.raw is not None,
        "observation_metadata_columns": int(len(adata.obs.columns)),
        "gene_metadata_columns": int(len(adata.var.columns)),
        "observation_names_unique": bool(adata.obs_names.is_unique),
        "gene_names_unique": bool(adata.var_names.is_unique),
        "observation_names_missing": int(adata.obs_names.isna().sum()),
        "gene_names_missing": int(adata.var_names.isna().sum()),
        "features_in_raw_X": (
            int(adata.raw.n_vars) if adata.raw is not None else None
        ),
    }
    print(f"  Cells: {adata.n_obs:,}")
    print(f"  Features in X: {adata.n_vars:,}")
    print(f"  raw.X available: {adata.raw is not None}")
    return result


def stage_2_matrix_verification(adata):
    print("\n[2/8] Expression matrix verification")
    result = {"X": inspect_matrix(adata.X)}
    print("  X sampled.")
    if adata.raw is not None:
        result["raw.X"] = inspect_matrix(adata.raw.X)
        print("  raw.X sampled.")
    else:
        result["raw.X"] = None
        print("  raw.X is not available.")
    return result


def stage_3_gene_identifier_inspection(adata):
    print("\n[3/8] Gene identifier inspection")
    names = pd.Index(adata.var_names.astype(str))
    result = {
        "identifier_source": "var_names",
        "number_of_features": int(len(names)),
        "unique_identifiers": int(names.nunique()),
        "duplicate_identifiers": int(names.duplicated().sum()),
        "empty_identifiers": int((names.str.strip() == "").sum()),
        "example_identifiers": names[:15].tolist(),
        "variable_metadata_columns": [str(c) for c in adata.var.columns],
        "candidate_identifier_columns": [],
    }
    candidates = {
        "gene_id", "gene_ids", "gene_symbol", "gene_symbols", "symbol",
        "ensembl", "ensembl_id", "feature_name", "feature_id"
    }
    for column in adata.var.columns:
        if str(column).strip().lower() in candidates:
            series = adata.var[column]
            result["candidate_identifier_columns"].append({
                "column": str(column),
                "dtype": str(series.dtype),
                "missing_values": int(series.isna().sum()),
                "examples": [str(x) for x in series.head(10).tolist()],
            })
    print(f"  Duplicate identifiers: {result['duplicate_identifiers']}")
    print(f"  Empty identifiers: {result['empty_identifiers']}")
    return result


def stage_4_cell_qc(adata):
    print("\n[4/8] Cell quality-control inspection")
    result = {"available_qc_columns": [], "column_statistics": {}}
    terms = [
        "n_genes", "n_counts", "total_counts", "percent_mito",
        "pct_counts", "mito", "quality", "qc"
    ]
    for column in adata.obs.columns:
        name = str(column)
        if not any(term in name.lower() for term in terms):
            continue
        result["available_qc_columns"].append(name)
        series = adata.obs[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce")
            valid = values.dropna()
            if len(valid):
                result["column_statistics"][name] = {
                    "non_missing": int(len(valid)),
                    "missing": int(values.isna().sum()),
                    "minimum": float(valid.min()),
                    "median": float(valid.median()),
                    "maximum": float(valid.max()),
                }
    print(f"  Potential QC columns: {result['available_qc_columns']}")
    return result


def stage_5_gene_qc(adata):
    print("\n[5/8] Gene quality-control inspection")
    rows = representative_indices(
        adata.n_obs, N_SAMPLE_CELLS, RANDOM_SEED + 2
    )
    cols = representative_indices(
        adata.n_vars, N_SAMPLE_GENES, RANDOM_SEED + 3
    )
    sample = extract_sample(adata.X, rows, cols)
    finite = np.isfinite(sample)
    detected = (sample > 0) & finite
    valid_per_gene = finite.sum(axis=0)
    detected_per_gene = detected.sum(axis=0)
    fractions = np.divide(
        detected_per_gene,
        valid_per_gene,
        out=np.zeros_like(detected_per_gene, dtype=float),
        where=valid_per_gene > 0,
    )
    result = {
        "method": "Representative sample of X",
        "sampled_cells": int(len(rows)),
        "sampled_genes": int(len(cols)),
        "genes_detected_in_at_least_one_sampled_cell": int(
            np.sum(detected_per_gene > 0)
        ),
        "genes_not_detected_in_sample": int(
            np.sum(detected_per_gene == 0)
        ),
        "mean_detection_fraction": float(fractions.mean()),
        "median_detection_fraction": float(np.median(fractions)),
        "note": (
            "Sample-based estimates only; no genes were removed. "
            "Full gene-level QC should follow matrix provenance checks."
        ),
    }
    print("  Sample-based gene detection completed.")
    return result


def stage_6_metadata(adata):
    print("\n[6/8] Metadata inspection")
    result = {
        "observation_columns": [str(c) for c in adata.obs.columns],
        "variable_columns": [str(c) for c in adata.var.columns],
        "unstructured_keys": [str(k) for k in adata.uns.keys()],
        "selected_metadata_summaries": {},
    }
    candidate_columns = [
        "Site", "patient", "patient_id", "sample", "sample_id",
        "cell_type", "celltype", "tissue", "cancer", "disease",
        "malignant", "tumor_type",
    ]
    for column in candidate_columns:
        if column not in adata.obs.columns:
            continue
        series = adata.obs[column]
        counts = series.value_counts(dropna=False).head(30)
        result["selected_metadata_summaries"][column] = {
            "unique_values": int(series.nunique(dropna=True)),
            "missing_values": int(series.isna().sum()),
            "value_counts": {
                str(key): int(value) for key, value in counts.items()
            },
        }
    print("  Metadata inspection completed.")
    return result


def stage_7_normalization_readiness(matrix_results):
    print("\n[7/8] Normalization readiness assessment")
    result = {
        "normalization_performed": False,
        "filtering_performed": False,
        "decision": "Further investigation required",
        "checks": [],
        "reason": (
            "Numerical samples alone cannot prove whether a matrix contains "
            "raw counts, normalized expression, or transformed expression."
        ),
    }
    for matrix_name, stats in matrix_results.items():
        if stats is None or "integer_like_fraction" not in stats:
            continue
        result["checks"].append({
            "matrix": matrix_name,
            "integer_like_fraction": stats["integer_like_fraction"],
            "negative_values_in_sample": stats["negative_values"],
            "interpretation": (
                "Preliminary numerical evidence only; review source "
                "documentation before choosing normalization."
            ),
        })
    result["recommended_next_steps"] = [
        "Review the original study's data-processing methods.",
        "Establish the provenance of X and raw.X.",
        "Determine whether original raw counts are available.",
        "Choose normalization only after provenance is known.",
    ]
    print("  No normalization or filtering will be performed.")
    return result


def stage_8_output_validation(report):
    print("\n[8/8] Output validation")
    required = [
        "dataset_validation", "matrix_verification",
        "gene_identifier_inspection", "cell_quality_control",
        "gene_quality_control", "metadata_inspection",
        "normalization_readiness",
    ]
    missing = [section for section in required if section not in report]
    result = {
        "required_sections_present": len(missing) == 0,
        "missing_sections": missing,
        "original_dataset_modified": False,
        "output_report": str(REPORT_FILE),
    }
    print("  All required sections present:", result["required_sections_present"])
    return result


def main():
    print("=" * 70)
    print("COLORECTAL CANCER COMPLETE PREPROCESSING ANALYSIS")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input dataset not found:\n{INPUT_FILE}")

    report = {
        "project": "BiSpec Pairwise AI",
        "dataset": "Colorectal cancer",
        "input_file": str(INPUT_FILE),
        "input_modified": False,
        "stages_completed": [],
        "warnings": [
            "This program performs inspection and validation only.",
            "It does not normalize, filter, or rewrite expression data.",
            "This dataset has a small number of cells and should not alone "
            "be treated as generalizable biological validation.",
        ],
    }
    adata = None

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            adata = ad.read_h5ad(INPUT_FILE, backed="r")

        report["dataset_validation"] = stage_1_dataset_validation(adata)
        report["stages_completed"].append("Dataset validation")

        report["matrix_verification"] = stage_2_matrix_verification(adata)
        report["stages_completed"].append("Expression matrix verification")

        report["gene_identifier_inspection"] = (
            stage_3_gene_identifier_inspection(adata)
        )
        report["stages_completed"].append("Gene identifier inspection")

        report["cell_quality_control"] = stage_4_cell_qc(adata)
        report["stages_completed"].append("Cell quality-control inspection")

        report["gene_quality_control"] = stage_5_gene_qc(adata)
        report["stages_completed"].append("Gene quality-control inspection")

        report["metadata_inspection"] = stage_6_metadata(adata)
        report["stages_completed"].append("Metadata inspection")

        report["normalization_readiness"] = (
            stage_7_normalization_readiness(report["matrix_verification"])
        )
        report["stages_completed"].append(
            "Normalization readiness assessment"
        )

        report["output_validation"] = stage_8_output_validation(report)
        report["stages_completed"].append("Output validation")

        with open(REPORT_FILE, "w", encoding="utf-8") as file:
            json.dump(
                json_safe(report),
                file,
                indent=4,
                ensure_ascii=False,
            )

        print("\n" + "=" * 70)
        print("ANALYSIS COMPLETED")
        print("=" * 70)
        print(f"Stages completed: {len(report['stages_completed'])}")
        print("\nReport saved to:")
        print(REPORT_FILE)
        print("\nOriginal dataset remains unchanged.")

    finally:
        if adata is not None:
            adata.file.close()


if __name__ == "__main__":
    main()
