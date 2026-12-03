from pathlib import Path
import anndata as ad
import numpy as np
from scipy.sparse import issparse
import json

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Breast": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}

results = {}

for name, path in DATASETS.items():
    print(f"\nChecking {name}...")

    data = ad.read_h5ad(path, backed="r")
    matrix = data.raw.X
    integer_like = True
    negative_values = 0
    minimum = float("inf")
    maximum = float("-inf")

    for start in range(0, matrix.shape[0], 500):
        batch = matrix[start:start + 500, :]

        values = batch.data if issparse(batch) else np.asarray(batch).ravel()
        values = values[np.isfinite(values)]

        if len(values):
            minimum = min(minimum, float(values.min()))
            maximum = max(maximum, float(values.max()))
            negative_values += int((values < 0).sum())

            if not np.allclose(values, np.round(values), atol=1e-5):
                integer_like = False

    results[name] = {
        "shape": list(matrix.shape),
        "integer_like": integer_like,
        "negative_values": negative_values,
        "minimum": minimum,
        "maximum": maximum
    }

    print(results[name])
    data.file.close()

output = ROOT / "results/characterization/normalization_input_check.json"
output.write_text(json.dumps(results, indent=4), encoding="utf-8")

print("\nSaved:", output)
