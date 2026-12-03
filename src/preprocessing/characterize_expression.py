from pathlib import Path
import anndata as ad
import numpy as np
import json
import warnings
from scipy.sparse import issparse

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver Cancer": ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad",
    "Breast Cancer": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal Cancer": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}


def characterize(matrix):
    sample = matrix[:min(500, matrix.shape[0]),
                    :min(3000, matrix.shape[1])]

    if issparse(sample):
        values = sample.data.astype(np.float64)
        total_values = sample.shape[0] * sample.shape[1]
        zero_percentage = 100 * (
            1 - len(values) / total_values
        )
    else:
        array = np.asarray(sample, dtype=np.float64)
        values = array.ravel()
        zero_percentage = 100 * np.mean(array == 0)

    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return {"error": "No finite expression values"}

    return {
        "sample_shape": list(sample.shape),
        "minimum": float(finite.min()),
        "maximum": float(finite.max()),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "zero_percentage": float(zero_percentage),
        "negative_values": int(np.sum(finite < 0)),
        "integer_like": bool(
            np.allclose(finite, np.round(finite), atol=1e-5)
        ),
        "non_finite_values": int(
            values.size - finite.size
        )
    }


results = {}

print("\nBSPAI - COMBINED EXPRESSION CHARACTERIZATION")
print("=" * 60)

for name, path in DATASETS.items():

    print(f"\nDATASET: {name}")
    data = None

    try:
        if not path.exists():
            raise FileNotFoundError(path)

        data = ad.read_h5ad(path, backed="r")

        result = {
            "file": str(path.relative_to(ROOT)),
            "cells": int(data.n_obs),
            "genes": int(data.n_vars),
            "main_matrix": characterize(data.X),
            "raw_matrix": (
                characterize(data.raw.X)
                if data.raw is not None else None
            ),
            "metadata_columns": list(data.obs.columns),
            "gene_annotation_columns": list(data.var.columns),
            "uns_keys": list(data.uns.keys())
        }

        results[name] = result

        print("Cells:", result["cells"])
        print("Genes:", result["genes"])
        print("Main matrix:", result["main_matrix"])
        print("Raw matrix:", result["raw_matrix"])

    except Exception as error:
        results[name] = {"error": str(error)}
        print("ERROR:", error)

    finally:
        if data is not None:
            data.file.close()


output_dir = ROOT / "results/characterization"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "combined_expression_characterization.json"

output_file.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("CHARACTERIZATION COMPLETED")
print("Datasets:", len(results))
print("Report:", output_file)
