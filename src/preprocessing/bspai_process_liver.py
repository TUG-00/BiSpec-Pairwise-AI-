"""
Fast liver expression assessment and safe processing for BSPAI.

This script does NOT pretend transformed values are raw counts.
It checks the liver H5AD matrices and metadata, then creates a clearly
labelled processed-expression file from the existing .raw.X values,
without applying count-based normalization again.

If a genuine integer-like, nonnegative count layer is discovered, it will
instead normalize that count matrix to 10,000 counts/cell + log1p.
Original H5AD is never modified.
"""
from pathlib import Path
import json
import anndata as ad
import numpy as np
import scipy.sparse as sp
import scanpy as sc

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad"
OUT_DIR = ROOT / "data/processed/normalized"
REPORT_DIR = ROOT / "results/normalization"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def values_of(x):
    return x.data if sp.issparse(x) else np.asarray(x).ravel()

def inspect(x, label):
    minimum, maximum = float("inf"), float("-inf")
    negatives, integer_like, n_values = 0, True, 0
    for start in range(0, x.shape[0], 1000):
        batch = x[start:start+1000, :]
        vals = values_of(batch)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            n_values += int(vals.size)
            minimum = min(minimum, float(vals.min()))
            maximum = max(maximum, float(vals.max()))
            negatives += int((vals < -1e-6).sum())
            if not np.allclose(vals, np.round(vals), atol=1e-5):
                integer_like = False
    return {
        "matrix": label, "shape": list(x.shape),
        "stored_values_checked": n_values,
        "minimum": minimum if n_values else None,
        "maximum": maximum if n_values else None,
        "negative_values": negatives,
        "integer_like": integer_like
    }

def main():
    print("Opening liver dataset...", flush=True)
    a = ad.read_h5ad(SOURCE)
    checks = [inspect(a.X, "X")]
    if a.raw is not None:
        checks.append(inspect(a.raw.X, ".raw.X"))
    count_layers = []
    for layer in a.layers.keys():
        r = inspect(a.layers[layer], f"layers[{layer!r}]")
        checks.append(r)
        if r["integer_like"] and r["negative_values"] == 0:
            count_layers.append(layer)

    print("Matrix checks:")
    for item in checks:
        print(item)

    # Choose only a verified count layer. Otherwise preserve the existing
    # processed .raw.X matrix and explicitly do not count-normalize it.
    if count_layers:
        selected = count_layers[0]
        print(f"Found count-like layer {selected!r}; normalizing it...", flush=True)
        result = a.copy()
        result.X = a.layers[selected].copy()
        sc.pp.normalize_total(result, target_sum=10000)
        sc.pp.log1p(result)
        method = f"count layer {selected}: normalize_total(10000) + log1p"
        status = "NORMALIZED_FROM_COUNT_LAYER"
    elif a.raw is not None:
        print("No verified count layer found. Saving existing .raw.X as processed expression; no second normalization.", flush=True)
        result = a.raw.to_adata()
        method = "existing .raw.X preserved; count normalization not applied because matrix is already transformed"
        status = "PROCESSED_EXPRESSION_PRESERVED_NOT_RENORMALIZED"
    else:
        raise RuntimeError("No raw matrix or verified count layer available; cannot safely create output.")

    result.uns["bspai_liver_processing"] = {
        "status": status,
        "method": method,
        "source_file": str(SOURCE),
        "note": "Original source file unchanged. This is not claimed to be raw-count normalization unless a count layer was verified."
    }
    output = OUT_DIR / "liver_processed_expression.h5ad"
    result.write_h5ad(output, compression="gzip")

    report = {
        "dataset": "Liver / GSE156625",
        "source": str(SOURCE),
        "matrix_checks": checks,
        "count_layers_detected": count_layers,
        "status": status,
        "method": method,
        "output": str(output),
        "shape": list(result.shape)
    }
    report_path = REPORT_DIR / "liver_processing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSTATUS: {status}")
    print("Output:", output)
    print("Report:", report_path)

if __name__ == "__main__":
    main()
