from pathlib import Path
import anndata as ad
import numpy as np
import json
import warnings
from scipy.sparse import issparse

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver": ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad",
    "Breast": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}


def matrix_stats(matrix):
    rows = min(500, matrix.shape[0])
    cols = min(3000, matrix.shape[1])

    sample = matrix[:rows, :cols]

    if issparse(sample):
        values = sample.data.astype(np.float64)
        zeros = rows * cols - sample.nnz
    else:
        array = np.asarray(sample, dtype=np.float64)
        values = array.ravel()
        zeros = np.count_nonzero(array == 0)

    finite = values[np.isfinite(values)]

    # Calculate library sizes in small row batches.
    library = []

    for start in range(0, matrix.shape[0], 200):
        end = min(start + 200, matrix.shape[0])
        batch = matrix[start:end, :]

        if issparse(batch):
            totals = np.asarray(batch.sum(axis=1)).ravel()
        else:
            totals = np.asarray(batch).sum(axis=1)

        library.extend(totals.tolist())

    library = np.asarray(library)

    return {
        "sample_shape": [rows, cols],
        "zero_percentage": round(
            100 * zeros / (rows * cols), 3
        ),
        "minimum": float(finite.min()) if finite.size else None,
        "maximum": float(finite.max()) if finite.size else None,
        "mean": float(finite.mean()) if finite.size else None,
        "median": float(np.median(finite)) if finite.size else None,
        "negative_values": int(np.sum(finite < 0)),
        "integer_like": bool(np.allclose(
            finite, np.round(finite), atol=1e-5
        )),
        "non_finite_values": int(values.size - finite.size),
        "library_size": {
            "minimum": float(library.min()),
            "median": float(np.median(library)),
            "maximum": float(library.max())
        }
    }


results = {}

print("\nBSPAI - COMBINED EXPRESSION VERIFICATION")
print("=" * 55)

for name, path in DATASETS.items():
    print(f"\nChecking {name}...")
    data = None

    try:
        if not path.exists():
            raise FileNotFoundError(path)

        data = ad.read_h5ad(path, backed="r")

        results[name] = {
            "file": str(path.relative_to(ROOT)),
            "cells": int(data.n_obs),
            "main_genes": int(data.n_vars),
            "main_gene_names_unique": bool(data.var_names.is_unique),
            "cell_names_unique": bool(data.obs_names.is_unique),
            "main_matrix": matrix_stats(data.X),
            "raw_genes": (
                int(data.raw.n_vars) if data.raw is not None else None
            ),
            "raw_matrix": (
                matrix_stats(data.raw.X)
                if data.raw is not None else None
            ),
            "obs_columns": list(data.obs.columns),
            "var_columns": list(data.var.columns),
            "raw_var_columns": (
                list(data.raw.var.columns)
                if data.raw is not None else None
            ),
            "uns_keys": list(data.uns.keys())
        }

        print("Cells:", results[name]["cells"])
        print("Main genes:", results[name]["main_genes"])
        print("Raw genes:", results[name]["raw_genes"])
        print("Main zero %:",
              results[name]["main_matrix"]["zero_percentage"])
        print("Raw zero %:",
              results[name]["raw_matrix"]["zero_percentage"]
              if results[name]["raw_matrix"] else "Unavailable")
        print("Main library sizes:",
              results[name]["main_matrix"]["library_size"])
        print("Raw library sizes:",
              results[name]["raw_matrix"]["library_size"]
              if results[name]["raw_matrix"] else "Unavailable")
        print("STATUS: SUCCESS")

    except Exception as error:
        results[name] = {
            "status": "FAILED",
            "error": str(error)
        }
        print("ERROR:", error)

    finally:
        if data is not None:
            data.file.close()


output_dir = ROOT / "results/characterization"
output_dir.mkdir(parents=True, exist_ok=True)

output = output_dir / "combined_expression_verification.json"
output.write_text(json.dumps(results, indent=4), encoding="utf-8")

print("\n" + "=" * 55)
print("VERIFICATION COMPLETED")
print("Successful:", sum(
    1 for x in results.values() if "error" not in x
))
print("Failed:", sum(
    1 for x in results.values() if "error" in x
))
print("Report:", output)
