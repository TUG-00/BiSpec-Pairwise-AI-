from pathlib import Path
import json
import numpy as np
import scanpy as sc
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
JOBS = [
    {
        "name": "Breast",
        "source": ROOT / "backup_supplementary" / "breast_cancer.h5ad",
        "normalized": ROOT / "data" / "processed" / "normalized" / "breast_normalized.h5ad",
    },
    {
        "name": "Colorectal",
        "source": ROOT / "backup_supplementary" / "colorectal_cancer.h5ad",
        "normalized": ROOT / "data" / "processed" / "normalized" / "colorectal_normalized.h5ad",
    },
]
REPORT_DIR = ROOT / "results" / "normalization"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def row_sums(matrix):
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    return sums.astype(np.float64, copy=False)


def validate_counts(source, normalized, name):
    if source.raw is None:
        raise RuntimeError(f"{name}: original source has no .raw matrix; refusing to guess counts.")

    counts = source.raw.X
    if counts.shape != normalized.shape:
        raise RuntimeError(
            f"{name}: source .raw.X shape {counts.shape} does not match normalized shape "
            f"{normalized.shape}."
        )
    if not source.obs_names.equals(normalized.obs_names):
        raise RuntimeError(f"{name}: cell order/names differ between source and normalized file.")
    if not source.raw.var_names.equals(normalized.var_names):
        raise RuntimeError(f"{name}: gene order/names differ between source and normalized file.")

    values = counts.data if sparse.issparse(counts) else np.asarray(counts).ravel()
    if values.size == 0:
        raise RuntimeError(f"{name}: count matrix is empty.")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise RuntimeError(f"{name}: source .raw.X contains non-finite or negative values.")

    deviations = np.abs(values.astype(np.float64) - np.rint(values.astype(np.float64)))
    max_dev = float(deviations.max(initial=0))
    if max_dev > 0.01:
        raise RuntimeError(
            f"{name}: .raw.X is not sufficiently integer-like (max deviation {max_dev:.6g}); "
            "no counts layer was written."
        )

    if sparse.issparse(counts):
        counts_int = counts.copy()
        counts_int.data = np.rint(counts_int.data).astype(np.int32)
        counts_int.eliminate_zeros()
    else:
        counts_int = sparse.csr_matrix(np.rint(np.asarray(counts)).astype(np.int32))

    sums = row_sums(counts_int)
    metadata_checks = []
    for col in source.obs.columns:
        try:
            candidate = np.asarray(source.obs[col], dtype=np.float64)
        except (TypeError, ValueError):
            continue
        valid = np.isfinite(candidate) & (candidate >= 0)
        if valid.sum() < len(sums) * 0.95:
            continue
        x, y = sums[valid], candidate[valid]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        corr = float(np.corrcoef(x, y)[0, 1])
        rel = np.abs(x - y) / np.maximum(x, 1.0)
        metadata_checks.append({
            "column": str(col),
            "correlation": corr,
            "median_relative_error": float(np.median(rel)),
            "p95_relative_error": float(np.quantile(rel, 0.95)),
            "exact_match_fraction": float(np.mean(x == y)),
        })

    best = max(metadata_checks, key=lambda r: r["correlation"]) if metadata_checks else None
    if best is None or best["correlation"] < 0.999 or best["p95_relative_error"] > 1e-4:
        raise RuntimeError(
            f"{name}: count matrix failed metadata validation. Best match: {best}. "
            "No counts layer was written."
        )

    return counts_int, {
        "shape": list(counts_int.shape),
        "max_deviation_from_integer": max_dev,
        "validated_metadata_column": best["column"],
        "metadata_correlation": best["correlation"],
        "metadata_p95_relative_error": best["p95_relative_error"],
        "metadata_exact_match_fraction": best["exact_match_fraction"],
    }


def main():
    results = {}
    for job in JOBS:
        name = job["name"]
        print(f"\n--- {name}: loading original and normalized files ---", flush=True)
        if not job["source"].exists():
            raise FileNotFoundError(f"Missing original source: {job['source']}")
        if not job["normalized"].exists():
            raise FileNotFoundError(f"Missing normalized file: {job['normalized']}")

        source = sc.read_h5ad(job["source"])
        normalized = sc.read_h5ad(job["normalized"])

        if "counts" in normalized.layers:
            print(f"{name}: counts layer already exists; leaving it unchanged.", flush=True)
            results[name] = {"status": "ALREADY_PRESENT", "shape": list(normalized.shape)}
            continue

        counts_int, metrics = validate_counts(source, normalized, name)
        normalized.layers["counts"] = counts_int

        temp_path = job["normalized"].with_name(job["normalized"].stem + "_with_counts.tmp.h5ad")
        normalized.write_h5ad(temp_path, compression="gzip")
        # Reopen the temporary file before replacing the original.
        check = sc.read_h5ad(temp_path, backed="r")
        if "counts" not in check.layers or check.shape != normalized.shape:
            check.file.close()
            temp_path.unlink(missing_ok=True)
            raise RuntimeError(f"{name}: saved file verification failed; original file preserved.")
        check.file.close()
        temp_path.replace(job["normalized"])

        results[name] = {"status": "COUNTS_LAYER_ADDED_AND_VERIFIED", **metrics}
        print(f"{name}: counts layer added and file verified.", flush=True)

    report = {
        "purpose": "Restore validated original integer-like count matrices as layers['counts'] "
                   "without changing normalized expression in X.",
        "datasets": results,
    }
    report_path = REPORT_DIR / "combined_counts_recovery_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nCOMBINED COUNTS RECOVERY FINISHED")
    print(json.dumps(report, indent=2))
    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
