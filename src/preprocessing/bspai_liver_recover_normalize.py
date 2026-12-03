"""
BSPAI Liver: provenance-checked recovery and normalization.

Key test:
If .raw.X is log1p(raw counts), then expm1(.raw.X) should recover
integer-like counts and each cell's recovered count sum should match
obs['n_counts'] (within numerical tolerance).

Only if BOTH tests pass will this script normalize the recovered counts.
Otherwise it stops and reports why. Original H5AD is never modified.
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

TOL_INTEGER = 1e-4
MIN_CORRELATION = 0.999
MAX_MEDIAN_RELATIVE_ERROR = 0.01
TARGET_SUM = 10000


def to_dense_vector(x):
    return np.asarray(x).ravel().astype(np.float64)


def main():
    print("Loading Liver dataset...", flush=True)
    adata = ad.read_h5ad(SOURCE)

    if adata.raw is None:
        raise RuntimeError("No .raw matrix exists; cannot test recovery.")

    if "n_counts" not in adata.obs:
        raise RuntimeError("obs['n_counts'] is missing; cannot validate recovered counts.")

    print("Testing whether .raw.X is log1p(counts)...", flush=True)
    logged = adata.raw.X

    # Invert log1p on stored values. Sparse zeros remain zeros.
    if sp.issparse(logged):
        recovered = logged.tocsr(copy=True).astype(np.float64)
        recovered.data = np.expm1(recovered.data)
        recovered.eliminate_zeros()
        stored = recovered.data
        recovered_sums = to_dense_vector(recovered.sum(axis=1))
    else:
        logged_array = np.asarray(logged, dtype=np.float64)
        recovered = np.expm1(logged_array)
        stored = recovered.ravel()
        recovered_sums = recovered.sum(axis=1)

    integer_like = bool(
        stored.size > 0
        and np.all(np.isfinite(stored))
        and np.all(stored >= -TOL_INTEGER)
        and np.all(np.abs(stored - np.rint(stored)) <= TOL_INTEGER)
    )

    metadata_sums = to_dense_vector(adata.obs["n_counts"].to_numpy())
    valid = (
        np.isfinite(recovered_sums)
        & np.isfinite(metadata_sums)
        & (metadata_sums > 0)
    )
    if valid.sum() < 100:
        raise RuntimeError("Too few valid cells to compare recovered counts with n_counts.")

    corr = float(np.corrcoef(recovered_sums[valid], metadata_sums[valid])[0, 1])
    relative_errors = np.abs(recovered_sums[valid] - metadata_sums[valid]) / metadata_sums[valid]
    median_relative_error = float(np.median(relative_errors))
    p95_relative_error = float(np.quantile(relative_errors, 0.95))

    checks = {
        "source_shape": list(adata.raw.X.shape),
        "recovered_values_integer_like": integer_like,
        "recovered_values_min": float(stored.min()) if stored.size else None,
        "recovered_values_max": float(stored.max()) if stored.size else None,
        "cells_compared": int(valid.sum()),
        "correlation_recovered_sum_vs_obs_n_counts": corr,
        "median_relative_sum_error": median_relative_error,
        "p95_relative_sum_error": p95_relative_error,
        "criteria": {
            "integer_like": "all recovered stored values are nonnegative and integer-like",
            "metadata_match": f"correlation >= {MIN_CORRELATION} and median relative error <= {MAX_MEDIAN_RELATIVE_ERROR}"
        }
    }

    metadata_match = (
        corr >= MIN_CORRELATION
        and median_relative_error <= MAX_MEDIAN_RELATIVE_ERROR
    )

    if not integer_like or not metadata_match:
        report = {
            "status": "STOPPED_NOT_NORMALIZED",
            "reason": "The .raw.X values could not be safely verified as log1p(raw counts).",
            "checks": checks
        }
        report_path = REPORT_DIR / "liver_recovery_normalization_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nSAFETY STOP: raw counts were not verified. No normalized file was created.")
        print(json.dumps(checks, indent=2))
        print("Report:", report_path)
        return

    print("Recovery checks passed. Building count-based AnnData...", flush=True)
    # Use raw feature annotations and original cell metadata.
    result = ad.AnnData(
        X=recovered,
        obs=adata.obs.copy(),
        var=adata.raw.var.copy()
    )

    # Preserve recovered counts, then normalize and log-transform X.
    result.layers["counts"] = recovered.copy()
    sc.pp.normalize_total(result, target_sum=TARGET_SUM)
    sc.pp.log1p(result)

    result.uns["bspai_normalization"] = {
        "status": "NORMALIZED_FROM_RECOVERED_COUNTS",
        "source_matrix": "input .raw.X",
        "recovery": "expm1(.raw.X), verified against obs['n_counts']",
        "method": "scanpy.pp.normalize_total(target_sum=10000) followed by scanpy.pp.log1p",
        "target_sum": TARGET_SUM,
        "validation": checks
    }

    output = OUT_DIR / "liver_normalized.h5ad"
    result.write_h5ad(output, compression="gzip")

    report = {
        "status": "NORMALIZED_FROM_RECOVERED_COUNTS",
        "output": str(output),
        "shape": list(result.shape),
        "checks": checks
    }
    report_path = REPORT_DIR / "liver_recovery_normalization_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nSUCCESS: Liver count recovery and normalization completed.")
    print("Output:", output)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
