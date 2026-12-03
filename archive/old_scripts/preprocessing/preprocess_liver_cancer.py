"""
BiSpec Pairwise AI
Liver Cancer Expression Matrix Validation

This script validates expression matrices without modifying
the original dataset.
"""

import json
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse


# 1. Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "GSE156625_HCCscanpyobj.h5ad"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "preprocessing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = OUTPUT_DIR / "liver_cancer_validation.json"


# 2. Inspect a sample of an expression matrix
def inspect_matrix(matrix, name):

    rows = min(256, matrix.shape[0])
    columns = min(512, matrix.shape[1])

    sample = matrix[:rows, :columns]

    if sparse.issparse(sample):
        values = sample.toarray()
    elif hasattr(sample, "to_memory") and not isinstance(
        sample, np.ndarray
    ):
        sample = sample.to_memory()

        values = (
            sample.toarray()
            if sparse.issparse(sample)
            else np.asarray(sample)
        )
    else:
        values = np.asarray(sample)

    values = values.astype(np.float64, copy=False)

    finite_mask = np.isfinite(values)
    finite_values = values[finite_mask]

    result = {
        "matrix_name": name,
        "shape": [
            int(matrix.shape[0]),
            int(matrix.shape[1]),
        ],
        "sample_shape": list(values.shape),
        "sample_all_finite": bool(finite_mask.all()),
        "sample_negative_count": int(
            np.count_nonzero(finite_values < 0)
        ),
        "sample_nonzero_fraction": float(
            np.count_nonzero(values) / values.size
        ),
    }

    if finite_values.size:
        result["sample_min"] = float(finite_values.min())
        result["sample_max"] = float(finite_values.max())

        result["sample_integer_like_fraction"] = float(
            np.mean(
                np.isclose(
                    finite_values,
                    np.round(finite_values),
                    atol=1e-6,
                )
            )
        )

    result["note"] = (
        "Only a sample was checked. Matrix provenance must be "
        "confirmed before normalization."
    )

    return result


# 3. Main validation
def main():

    print("\n=== Liver Cancer Matrix Validation ===")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    adata = None

    try:
        adata = ad.read_h5ad(
            INPUT_FILE,
            backed="r",
        )

        report = {
            "dataset": "Liver cancer / HCC",
            "input_file": str(INPUT_FILE),
            "file_size_bytes": INPUT_FILE.stat().st_size,
            "opened_successfully": True,
            "cells": int(adata.n_obs),
            "features_in_X": int(adata.n_vars),
            "X_dtype": str(adata.X.dtype),
            "raw_available": adata.raw is not None,
            "cell_metadata_columns": [
                str(column)
                for column in adata.obs.columns
            ],
            "gene_metadata_columns": [
                str(column)
                for column in adata.var.columns
            ],
            "X": inspect_matrix(
                adata.X,
                "X",
            ),
        }

        print(f"Cells: {adata.n_obs:,}")
        print(f"Features in X: {adata.n_vars:,}")
        print("Checking X matrix sample...")

        if adata.raw is not None:

            report["raw_features"] = int(
                adata.raw.n_vars
            )

            report["raw_X"] = inspect_matrix(
                adata.raw.X,
                "raw.X",
            )

            print(
                f"Features in raw.X: {adata.raw.n_vars:,}"
            )

            print("Checking raw.X matrix sample...")

        else:
            report["raw_features"] = None
            report["raw_X"] = None

        report["preprocessing_status"] = (
            "Validation only. Confirm expression matrix provenance "
            "before choosing normalization or filtering."
        )

        report["input_modified"] = False

    finally:
        if adata is not None:
            adata.file.close()

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nValidation completed successfully.")

    print(
        f"Report saved to: {REPORT_FILE}"
    )

    print(
        "No normalization or filtering was performed."
    )


if __name__ == "__main__":
    main()