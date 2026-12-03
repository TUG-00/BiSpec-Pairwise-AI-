"""
BSPAI normalization
-------------------
Safely checks whether Breast and Colorectal .raw.X matrices look like raw
counts, compares per-cell matrix sums with available count metadata, and
normalizes only when the evidence is sufficiently strong.

Original H5AD files are never overwritten.
Liver is deliberately skipped because prior inspection found transformed,
non-count-like matrices and no verified raw-count layer.
"""

from pathlib import Path
import json
import warnings

import anndata as ad
import numpy as np
import scipy.sparse as sp
import scanpy as sc

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "processed" / "normalized"
REPORT_DIR = ROOT / "results" / "normalization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "breast": {
        "path": ROOT / "backup_supplementary" / "breast_cancer.h5ad",
        "metadata_candidates": ["nCount_RNA", "n_counts", "total_counts"],
    },
    "colorectal": {
        "path": ROOT / "backup_supplementary" / "colorectal_cancer.h5ad",
        "metadata_candidates": ["total_counts", "n_counts"],
    },
}

TARGET_SUM = 10_000
INTEGER_TOLERANCE = 1e-6
MIN_METADATA_CORRELATION = 0.98
MAX_MEDIAN_RATIO_DEVIATION = 0.05


def sparse_values(matrix):
    if sp.issparse(matrix):
        return matrix.data
    return np.asarray(matrix).ravel()


def inspect_count_matrix(matrix):
    values = sparse_values(matrix)
    if values.size == 0:
        return {"nonzero_values": 0, "negative_values": 0,
                "integer_like": False, "minimum": None, "maximum": None}
    negative = int(np.count_nonzero(values < -INTEGER_TOLERANCE))
    integer_like = bool(np.all(np.abs(values - np.rint(values)) <= INTEGER_TOLERANCE))
    return {
        "nonzero_values": int(values.size),
        "negative_values": negative,
        "integer_like": integer_like,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


def compare_metadata(adata, row_sums, candidates):
    results = []
    for column in candidates:
        if column not in adata.obs.columns:
            continue
        metadata = np.asarray(adata.obs[column], dtype=float)
        valid = np.isfinite(metadata) & np.isfinite(row_sums)
        if valid.sum() < 20:
            continue
        x = row_sums[valid]
        y = metadata[valid]
        if np.std(x) == 0 or np.std(y) == 0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(x, y)[0, 1])
        positive = (x > 0) & (y > 0)
        median_ratio = float(np.median(x[positive] / y[positive])) if positive.any() else None
        ratio_deviation = abs(median_ratio - 1.0) if median_ratio is not None else None
        results.append({
            "column": column,
            "n_compared_cells": int(valid.sum()),
            "correlation": corr,
            "median_matrix_sum_to_metadata_ratio": median_ratio,
            "ratio_deviation_from_1": ratio_deviation,
        })
    return results


def process_dataset(name, config):
    source = config["path"]
    if not source.exists():
        return {"status": "SKIPPED - input file not found", "input": str(source)}

    print(f"\n[{name}] Opening {source.name} ...", flush=True)
    adata = ad.read_h5ad(source)

    if adata.raw is None:
        return {"status": "NOT NORMALIZED - no .raw matrix available"}

    raw = adata.raw.to_adata()
    matrix_report = inspect_count_matrix(raw.X)
    row_sums = np.asarray(raw.X.sum(axis=1)).ravel().astype(float)
    metadata_report = compare_metadata(adata, row_sums, config["metadata_candidates"])

    best_match = max(metadata_report, key=lambda x: x["correlation"], default=None)
    metadata_supported = bool(
        best_match
        and best_match["correlation"] >= MIN_METADATA_CORRELATION
        and best_match["ratio_deviation_from_1"] is not None
        and best_match["ratio_deviation_from_1"] <= MAX_MEDIAN_RATIO_DEVIATION
    )
    count_like = (
        matrix_report["integer_like"]
        and matrix_report["negative_values"] == 0
    )

    report = {
        "input": str(source),
        "shape": [int(raw.n_obs), int(raw.n_vars)],
        "raw_matrix_check": matrix_report,
        "metadata_comparisons": metadata_report,
        "best_metadata_match": best_match,
        "count_like": count_like,
        "metadata_supported": metadata_supported,
    }

    if not count_like or not metadata_supported:
        report["status"] = "NOT NORMALIZED - count provenance not sufficiently supported"
        print(f"[{name}] SAFETY STOP: evidence did not pass. No output written.", flush=True)
        return report

    print(f"[{name}] Count checks passed. Normalizing to {TARGET_SUM} counts/cell ...", flush=True)
    # Normalize a copy of .raw.X; original input and its .raw are untouched.
    sc.pp.normalize_total(raw, target_sum=TARGET_SUM)
    sc.pp.log1p(raw)
    raw.uns["bspai_normalization"] = {
        "method": "scanpy normalize_total + log1p",
        "target_sum": TARGET_SUM,
        "source_matrix": "input .raw.X",
        "count_provenance_check": "integer-like nonnegative values and matching per-cell count metadata",
    }

    output = OUTPUT_DIR / f"{name}_normalized.h5ad"
    raw.write_h5ad(output, compression="gzip")
    report["status"] = "NORMALIZED"
    report["output"] = str(output)
    report["normalization"] = {
        "method": "scanpy.pp.normalize_total followed by scanpy.pp.log1p",
        "target_sum": TARGET_SUM,
        "shape": [int(raw.n_obs), int(raw.n_vars)],
    }
    print(f"[{name}] Saved: {output}", flush=True)
    return report


def main():
    results = {}
    for name, config in DATASETS.items():
        try:
            results[name] = process_dataset(name, config)
        except Exception as exc:
            results[name] = {
                "status": "ERROR - no claim of successful normalization",
                "error": repr(exc),
            }
            print(f"[{name}] ERROR: {exc}", flush=True)

    results["liver"] = {
        "status": "SKIPPED",
        "reason": (
            "Previous inspection found negative/non-integer values in X and "
            "non-integer values in .raw.X. No verified raw-count matrix was "
            "identified, so count normalization would be unsafe."
        ),
    }

    report_path = REPORT_DIR / "normalization_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"\nReport saved: {report_path}", flush=True)
    print("\nFINAL STATUS")
    for name, result in results.items():
        print(f"  {name}: {result['status']}")


if __name__ == "__main__":
    main()
