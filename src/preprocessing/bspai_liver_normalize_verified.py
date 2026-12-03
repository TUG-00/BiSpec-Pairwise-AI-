"""
BSPAI Liver normalization — numerically robust recovery.

Earlier check showed expm1(.raw.X) cell sums match obs['n_counts'] with
correlation ~1 and median relative error ~1.4e-8. The strict integer test
failed because .raw.X is float32 log1p data and expm1 introduces tiny
floating-point deviations.

This script:
1. Reconstructs counts with expm1(.raw.X).
2. Checks deviation from nearest integer (must be <= 0.25 counts).
3. Rounds to integer counts.
4. Verifies rounded per-cell sums against obs['n_counts'].
5. Only then performs normalize_total(10000) + log1p.
Original input is never overwritten.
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

MAX_ROUNDING_DEVIATION = 0.25
MAX_MEDIAN_RELATIVE_ERROR = 1e-5
MAX_P95_RELATIVE_ERROR = 1e-4
TARGET_SUM = 10000


def main():
    print("Loading Liver dataset...", flush=True)
    adata = ad.read_h5ad(SOURCE)
    if adata.raw is None or "n_counts" not in adata.obs:
        raise RuntimeError("Required .raw matrix or obs['n_counts'] is missing.")

    print("Recovering counts using expm1(.raw.X)...", flush=True)
    x = adata.raw.X
    if sp.issparse(x):
        counts = x.tocsr(copy=True).astype(np.float64)
        counts.data = np.expm1(counts.data)
        counts.eliminate_zeros()
        vals = counts.data
    else:
        counts = np.expm1(np.asarray(x, dtype=np.float64))
        vals = counts.ravel()

    if vals.size == 0 or not np.all(np.isfinite(vals)) or np.any(vals < -1e-8):
        raise RuntimeError("Recovered values contain invalid or negative values.")

    deviations = np.abs(vals - np.rint(vals))
    max_dev = float(deviations.max())
    p99_dev = float(np.quantile(deviations, 0.99))
    frac_over_limit = float(np.mean(deviations > MAX_ROUNDING_DEVIATION))

    # Only round after confirming deviations are consistent with float precision.
    if max_dev > MAX_ROUNDING_DEVIATION:
        raise RuntimeError(
            f"Recovered values are not sufficiently count-like: max deviation={max_dev:.6g}"
        )

    if sp.issparse(counts):
        counts.data = np.rint(counts.data).astype(np.int64)
        counts.eliminate_zeros()
        recovered_sums = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    else:
        counts = np.rint(counts).astype(np.int64)
        recovered_sums = counts.sum(axis=1).astype(np.float64)

    metadata_sums = np.asarray(adata.obs["n_counts"], dtype=np.float64)
    valid = np.isfinite(metadata_sums) & (metadata_sums > 0)
    rel_error = np.abs(recovered_sums[valid] - metadata_sums[valid]) / metadata_sums[valid]
    correlation = float(np.corrcoef(recovered_sums[valid], metadata_sums[valid])[0, 1])
    median_error = float(np.median(rel_error))
    p95_error = float(np.quantile(rel_error, 0.95))
    exact_match_fraction = float(np.mean(recovered_sums[valid] == metadata_sums[valid]))

    checks = {
        "recovered_from": "expm1(.raw.X)",
        "max_deviation_from_nearest_integer_before_rounding": max_dev,
        "p99_deviation_from_nearest_integer": p99_dev,
        "fraction_values_over_0.25_deviation": frac_over_limit,
        "cells_compared": int(valid.sum()),
        "correlation_rounded_count_sums_vs_n_counts": correlation,
        "median_relative_sum_error_after_rounding": median_error,
        "p95_relative_sum_error_after_rounding": p95_error,
        "fraction_cells_with_exact_sum_match": exact_match_fraction
    }

    passed = (
        correlation >= 0.999
        and median_error <= MAX_MEDIAN_RELATIVE_ERROR
        and p95_error <= MAX_P95_RELATIVE_ERROR
    )
    if not passed:
        report = {"status": "STOPPED_NOT_NORMALIZED", "checks": checks}
        report_path = REPORT_DIR / "liver_recovery_normalization_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("SAFETY STOP: rounded counts did not match n_counts closely enough.")
        print(json.dumps(checks, indent=2))
        print("Report:", report_path)
        return

    print("Count recovery validated against obs['n_counts']. Normalizing...", flush=True)
    result = ad.AnnData(X=counts, obs=adata.obs.copy(), var=adata.raw.var.copy())
    result.layers["counts"] = counts.copy()
    sc.pp.normalize_total(result, target_sum=TARGET_SUM)
    sc.pp.log1p(result)
    result.uns["bspai_normalization"] = {
        "status": "NORMALIZED_FROM_RECOVERED_COUNTS",
        "recovery": "expm1(.raw.X), rounded to nearest integer after numerical precision check",
        "validation": "rounded per-cell count sums compared against obs['n_counts']",
        "method": "scanpy.pp.normalize_total(target_sum=10000) followed by scanpy.pp.log1p",
        "target_sum": TARGET_SUM,
        "validation_metrics": checks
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
    print("\nSUCCESS: Liver normalization completed.")
    print(json.dumps(checks, indent=2))
    print("Output:", output)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
