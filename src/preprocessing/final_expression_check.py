from pathlib import Path
import anndata as ad
import numpy as np
from scipy.sparse import issparse
import json

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver": ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad",
    "Breast": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}

OUTPUT = ROOT / "results/characterization"
OUTPUT.mkdir(parents=True, exist_ok=True)


def inspect_matrix(matrix, name):
    rows = min(300, matrix.shape[0])
    cols = min(2000, matrix.shape[1])

    sample = matrix[:rows, :cols]

    if issparse(sample):
        values = sample.data
    else:
        values = np.asarray(sample).ravel()

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {"status": "EMPTY"}

    return {
        "shape": list(matrix.shape),
        "sample_min": float(values.min()),
        "sample_max": float(values.max()),
        "sample_mean": float(values.mean()),
        "negative_values": int((values < 0).sum()),
        "integer_like": bool(
            np.allclose(values, np.round(values), atol=1e-5)
        ),
        "zero_fraction": float(
            (values == 0).sum() / len(values)
        )
    }


results = {}

for name, path in DATASETS.items():
    print(f"\nChecking {name}...")

    data = ad.read_h5ad(path, backed="r")

    result = {
        "cells": int(data.n_obs),
        "genes": int(data.n_vars),
        "obs_columns": list(data.obs.columns),
        "var_columns": list(data.var.columns),
        "layers": list(data.layers.keys()),
        "uns_keys": list(data.uns.keys()),
        "X": inspect_matrix(data.X, "X")
    }

    if data.raw is not None:
        result["raw"] = inspect_matrix(data.raw.X, "raw.X")
        result["raw_gene_count"] = int(data.raw.n_vars)
    else:
        result["raw"] = None

    print("Cells:", result["cells"])
    print("Genes:", result["genes"])
    print("Layers:", result["layers"])
    print("X:", result["X"])
    print("Raw:", result["raw"])

    results[name] = result
    data.file.close()

report = OUTPUT / "final_expression_check.json"
report.write_text(json.dumps(results, indent=4), encoding="utf-8")

print("\nFINAL EXPRESSION CHECK COMPLETED")
print("Report:", report)
