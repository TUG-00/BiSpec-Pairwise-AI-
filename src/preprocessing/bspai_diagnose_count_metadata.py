from pathlib import Path
import numpy as np
import scanpy as sc
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
JOBS = [
    ("Breast", ROOT / "backup_supplementary" / "breast_cancer.h5ad"),
    ("Colorectal", ROOT / "backup_supplementary" / "colorectal_cancer.h5ad"),
]

def sums(x):
    return np.asarray(x.sum(axis=1)).ravel().astype(np.float64)

for name, path in JOBS:
    print(f"\n===== {name} =====", flush=True)
    a = sc.read_h5ad(path)
    matrices = {"X": a.X}
    if a.raw is not None:
        matrices["raw.X"] = a.raw.X

    for matrix_name, matrix in matrices.items():
        values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
        integer_dev = np.abs(values.astype(np.float64) - np.rint(values.astype(np.float64)))
        print(f"\n{matrix_name}: shape={matrix.shape}, max_integer_deviation={integer_dev.max(initial=0):.8g}")
        row = sums(matrix)
        matches = []
        for col in a.obs.columns:
            try:
                meta = np.asarray(a.obs[col], dtype=np.float64)
            except (TypeError, ValueError):
                continue
            mask = np.isfinite(meta) & (meta >= 0)
            if mask.sum() < len(row) * 0.95:
                continue
            x, y = row[mask], meta[mask]
            if np.std(x) == 0 or np.std(y) == 0:
                continue
            rel = np.abs(x-y) / np.maximum(y, 1.0)
            matches.append((float(np.median(rel)), float(np.quantile(rel, .95)),
                            float(np.corrcoef(x, y)[0,1]), float(np.mean(x == y)), str(col)))
        for med, p95, corr, exact, col in sorted(matches)[:10]:
            print(f"{col}: median_rel={med:.8g}, p95_rel={p95:.8g}, corr={corr:.10f}, exact={exact:.4%}")
