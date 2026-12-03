from pathlib import Path
import json
import anndata as ad
import numpy as np
from scipy.sparse import issparse

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver Cancer": ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad",
    "Breast Cancer": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal Cancer": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}

def validate_matrix(matrix):
    sample = matrix[:min(200, matrix.shape[0]),
                    :min(2000, matrix.shape[1])]

    values = sample.data if issparse(sample) else np.asarray(sample).ravel()
    values = np.asarray(values, dtype=np.float64)

    return {
        "finite": bool(np.isfinite(values).all()),
        "negative_values": int(np.sum(values < 0)),
        "integer_like": bool(np.allclose(
            values, np.round(values), atol=1e-5
        )),
        "minimum": float(values.min()) if values.size else None,
        "maximum": float(values.max()) if values.size else None
    }

results = {}

print("\nBSPAI: THREE-DATASET VALIDATION")
print("=" * 55)

for name, path in DATASETS.items():
    print(f"\nValidating: {name}")
    data = None

    try:
        if not path.exists():
            raise FileNotFoundError(path)

        data = ad.read_h5ad(path, backed="r")

        result = {
            "file_exists": True,
            "cells": int(data.n_obs),
            "genes": int(data.n_vars),
            "unique_cell_names": bool(data.obs_names.is_unique),
            "unique_gene_names": bool(data.var_names.is_unique),
            "missing_cell_names": int(data.obs_names.isna().sum()),
            "missing_gene_names": int(data.var_names.isna().sum()),
            "metadata_columns": list(data.obs.columns),
            "main_matrix": validate_matrix(data.X),
            "raw_matrix": (
                validate_matrix(data.raw.X)
                if data.raw is not None else None
            ),
            "status": "CHECKED"
        }

        results[name] = result

        print("Cells:", result["cells"])
        print("Genes:", result["genes"])
        print("Unique genes:", result["unique_gene_names"])
        print("Unique cells:", result["unique_cell_names"])
        print("Main matrix:", result["main_matrix"])
        print("Raw matrix:", result["raw_matrix"])

    except Exception as error:
        results[name] = {
            "status": "FAILED",
            "error": str(error)
        }
        print("FAILED:", error)

    finally:
        if data is not None:
            data.file.close()

output_dir = ROOT / "results/validation"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "three_dataset_validation.json"
output_file.write_text(json.dumps(results, indent=4), encoding="utf-8")

print("\n" + "=" * 55)
print("VALIDATION COMPLETED")
print("Datasets checked:", len(results))
print("Report:", output_file)
