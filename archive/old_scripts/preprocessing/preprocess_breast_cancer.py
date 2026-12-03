"""
BiSpec Pairwise AI
Breast Cancer Expression Matrix Validation

Purpose:
    Validate the breast cancer dataset before preprocessing.

Safety:
    - Original dataset is never modified.
    - Dataset is opened in backed mode to reduce memory usage.
    - Matrix values are sampled, not exhaustively checked.
    - No normalization or filtering is performed yet.
"""

import json
from pathlib import Path

import anndata as ad
import numpy as np
from scipy import sparse


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "breast_cancer.h5ad"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "preprocessing"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = OUTPUT_DIR / "breast_cancer_validation.json"


# --------------------------------------------------
# 2. MATRIX VALIDATION FUNCTION
# --------------------------------------------------

def inspect_matrix(matrix, matrix_name):
    """Inspect a bounded sample of a dense or sparse matrix."""

    sample_rows = min(256, matrix.shape[0])
    sample_columns = min(512, matrix.shape[1])

    sample = matrix[:sample_rows, :sample_columns]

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

    if finite_values.size == 0:
        return {
            "matrix_name": matrix_name,
            "shape": list(matrix.shape),
            "sample_shape": list(values.shape),
            "all_sample_values_finite": False,
            "error": "No finite values were found in the sample.",
        }

    integer_like_fraction = float(
        np.mean(
            np.isclose(
                finite_values,
                np.round(finite_values),
                atol=1e-6,
            )
        )
    )

    return {
        "matrix_name": matrix_name,
        "shape": [
            int(matrix.shape[0]),
            int(matrix.shape[1]),
        ],
        "sample_shape": list(values.shape),
        "sample_all_finite": bool(finite_mask.all()),
        "sample_min": float(finite_values.min()),
        "sample_max": float(finite_values.max()),
        "sample_negative_count": int(
            np.count_nonzero(finite_values < 0)
        ),
        "sample_integer_like_fraction": integer_like_fraction,
        "sample_nonzero_fraction": float(
            np.count_nonzero(values) / values.size
        ),
        "note": (
            "Only a bounded matrix sample was checked. "
            "Integer-like values do not prove raw-count provenance."
        ),
    }


# --------------------------------------------------
# 3. DATASET VALIDATION
# --------------------------------------------------

def main():

    print("\n=== Breast Cancer Matrix Validation ===")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    report = {
        "dataset": "Breast cancer",
        "input_file": str(INPUT_FILE),
        "file_size_bytes": INPUT_FILE.stat().st_size,
        "validation_mode": "read-only",
    }

    adata = None

    try:
        print("Opening dataset in backed mode...")

        adata = ad.read_h5ad(
            INPUT_FILE,
            backed="r",
        )

        report["opened_successfully"] = True
        report["cells"] = int(adata.n_obs)
        report["genes_in_X"] = int(adata.n_vars)
        report["X_dtype"] = str(adata.X.dtype)
        report["raw_available"] = adata.raw is not None

        print(f"Cells: {adata.n_obs:,}")
        print(f"Features in X: {adata.n_vars:,}")

        print("\nChecking X matrix sample...")

        report["X"] = inspect_matrix(
            adata.X,
            "X",
        )

        if adata.raw is not None:

            print("Checking .raw.X matrix sample...")

            report["raw_X"] = inspect_matrix(
                adata.raw.X,
                "raw.X",
            )

            report["raw_features"] = int(
                adata.raw.n_vars
            )

        else:
            report["raw_X"] = None
            report["raw_features"] = None

        # Metadata needed for later analysis.
        obs_columns = [
            str(column)
            for column in adata.obs.columns
        ]

        var_columns = [
            str(column)
            for column in adata.var.columns
        ]

        report["cell_metadata_columns"] = obs_columns
        report["gene_metadata_columns"] = var_columns

        report["important_metadata"] = {
            column: column in obs_columns
            for column in [
                "cancer",
                "disease",
                "cell_type",
                "author_cell_type",
                "tissue",
                "donor_id",
                "sampleid",
                "metastatic_presentation",
            ]
        }

        report["preprocessing_status"] = (
            "Validation only. Matrix provenance must be established "
            "before choosing normalization and filtering."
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
    print(f"Report saved to: {REPORT_FILE}")

    print(
        "\nNo normalization or filtering was performed."
    )


if __name__ == "__main__":
    main()