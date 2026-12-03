from pathlib import Path
import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

BASE = Path(__file__).resolve().parents[2]
RAW = BASE / "data" / "raw"
RESULTS = BASE / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

FILE = RAW / "breast_cancer.h5ad"
OUTPUT = RESULTS / "breast_cancer_inspection.json"

SAMPLE_SIZE = 500
MAX_METADATA_CATEGORIES = 30


def inspect_matrix(matrix, name):
    """Inspect a matrix sample without loading the entire matrix."""

    rows = min(SAMPLE_SIZE, matrix.shape[0])
    cols = min(SAMPLE_SIZE, matrix.shape[1])

    sample = matrix[:rows, :cols]

    if sparse.issparse(sample):
        values = sample.data.astype(np.float64, copy=False)
        total_values = rows * cols
        nonzero = sample.nnz
    else:
        sample = np.asarray(sample, dtype=np.float64)
        values = sample.ravel()
        total_values = sample.size
        nonzero = np.count_nonzero(sample)

    finite = np.isfinite(values)
    finite_values = values[finite]

    result = {
        "shape": list(matrix.shape),
        "sample_rows": rows,
        "sample_columns": cols,
        "sample_all_finite": bool(finite.all()),
        "sample_min": (
            float(finite_values.min()) if finite_values.size else None
        ),
        "sample_max": (
            float(finite_values.max()) if finite_values.size else None
        ),
        "sample_negative_values": (
            int(np.sum(finite_values < 0)) if finite_values.size else 0
        ),
        "sample_integer_like": (
            bool(np.allclose(finite_values, np.rint(finite_values)))
            if finite_values.size else None
        ),
        "sample_nonzero_fraction": (
            float(nonzero / total_values) if total_values else 0.0
        ),
    }

    return result


def metadata_summary(frame):
    """Summarize metadata columns without dumping every category."""

    result = {}

    for column in frame.columns:
        series = frame[column]
        nonmissing = series.dropna()

        entry = {
            "dtype": str(series.dtype),
            "missing_values": int(series.isna().sum()),
            "unique_nonmissing": int(nonmissing.nunique()),
        }

        if (
            nonmissing.nunique() <= MAX_METADATA_CATEGORIES
            and nonmissing.nunique() > 0
        ):
            entry["value_counts"] = {
                str(key): int(value)
                for key, value in nonmissing.astype(str)
                    .value_counts().items()
            }

        result[str(column)] = entry

    return result


def inspect_dataset():
    if not FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {FILE}")

    report = {
        "dataset": "Breast cancer",
        "filename": FILE.name,
        "file_size_bytes": FILE.stat().st_size,
        "file_size_gb": round(FILE.stat().st_size / 1024**3, 3),
        "inspection_checks": {},
        "errors": [],
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adata = ad.read_h5ad(FILE, backed="r")

    try:
        report["cells"] = int(adata.n_obs)
        report["genes"] = int(adata.n_vars)
        report["matrix_dtype"] = str(adata.X.dtype)
        report["matrix_storage"] = type(adata.X).__name__
        report["layers"] = list(adata.layers.keys())
        report["raw_available"] = adata.raw is not None

        report["cell_metadata"] = metadata_summary(adata.obs)
        report["gene_metadata"] = metadata_summary(adata.var)

        gene_names = pd.Index(adata.var_names.astype(str))
        report["gene_identifier_checks"] = {
            "missing_or_empty_ids": int(
                gene_names.isna().sum()
                + (gene_names.str.strip() == "").sum()
            ),
            "duplicate_ids": int(gene_names.duplicated().sum()),
            "example_ids": gene_names[:10].tolist(),
        }

        report["matrices"] = {
            "X": inspect_matrix(adata.X, "X")
        }

        if adata.raw is not None:
            report["matrices"]["raw_X"] = inspect_matrix(
                adata.raw.X, "raw_X"
            )
            raw_genes = pd.Index(adata.raw.var_names.astype(str))
            report["raw_gene_identifier_checks"] = {
                "features": int(adata.raw.n_vars),
                "duplicate_ids": int(raw_genes.duplicated().sum()),
                "example_ids": raw_genes[:10].tolist(),
            }

        report["metadata_checks"] = {
            "has_cell_type_annotation": any(
                column.lower() in {
                    "cell_type", "author_cell_type", "celltype"
                }
                for column in adata.obs.columns
            ),
            "has_patient_or_donor_id": any(
                any(word in column.lower()
                    for word in ["patient", "donor"])
                for column in adata.obs.columns
            ),
            "has_sample_id": any(
                "sample" in column.lower()
                for column in adata.obs.columns
            ),
            "has_disease_annotation": any(
                column.lower() in {"disease", "cancer"}
                for column in adata.obs.columns
            ),
        }

        report["inspection_checks"] = {
            "file_opens": True,
            "nonzero_cells": adata.n_obs > 0,
            "nonzero_features": adata.n_vars > 0,
            "matrix_sample_finite": report["matrices"]["X"][
                "sample_all_finite"
            ],
            "gene_ids_unique": (
                report["gene_identifier_checks"]["duplicate_ids"] == 0
            ),
        }

    finally:
        adata.file.close()

    report["ready_for_preprocessing"] = (
        all(report["inspection_checks"].values())
        and report["inspection_checks"]["matrix_sample_finite"]
        and report["inspection_checks"]["gene_ids_unique"]
    )

    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nReport saved to: {OUTPUT}")


if __name__ == "__main__":
    inspect_dataset()