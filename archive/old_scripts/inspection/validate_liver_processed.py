from pathlib import Path
import json

import anndata as ad
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "liver_cancer_processed.h5ad"
OUTPUT_FILE = ROOT / "results" / "inspection" / "liver_processed_validation.json"

print("Starting liver dataset validation...")

adata = ad.read_h5ad(INPUT_FILE)

X = adata.X

if sparse.issparse(X):
    values = X.data
else:
    values = np.asarray(X).ravel()

if len(values) > 200000:
    rng = np.random.default_rng(42)
    values = rng.choice(values, 200000, replace=False)

finite = bool(np.isfinite(values).all())

report = {
    "dataset": "Liver Cancer",
    "cells": int(adata.n_obs),
    "genes": int(adata.n_vars),
    "matrix_shape": list(adata.shape),
    "matrix_type": str(type(X)),
    "unique_gene_names": bool(adata.var_names.is_unique),
    "unique_cell_names": bool(adata.obs_names.is_unique),
    "finite_values": finite,
    "sampled_minimum": float(np.min(values)) if len(values) else None,
    "sampled_maximum": float(np.max(values)) if len(values) else None,
    "valid_for_further_review": (
        adata.n_obs > 0
        and adata.n_vars > 100
        and adata.var_names.is_unique
        and finite
    )
}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\nVALIDATION RESULTS")
print(json.dumps(report, indent=4))

print("\nReport saved:", OUTPUT_FILE)

adata.file.close() if adata.isbacked else None