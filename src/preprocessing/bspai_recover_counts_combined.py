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
        "target": ROOT / "data" / "processed" / "normalized" / "breast_normalized.h5ad",
    },
    {
        "name": "Colorectal",
        "source": ROOT / "backup_supplementary" / "colorectal_cancer.h5ad",
        "target": ROOT / "data" / "processed" / "normalized" / "colorectal_normalized.h5ad",
    },
]
REPORT = ROOT / "results" / "normalization" / "combined_counts_recovery_report.json"


def matrix_values(matrix):
    return matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()


def row_sums(matrix):
    return np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)


def metadata_comparisons(obs, count_sums):
    rows = []
    for column in obs.columns:
        try:
            values = np.asarray(obs[column], dtype=np.float64)
        except (TypeError, ValueError):
            continue
        mask = np.isfinite(values) & (values >= 0)
        if mask.sum() < max(10, int(len(count_sums) * 0.95)):
            continue
        x, y = count_sums[mask], values[mask]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        relative = np.abs(x - y) / np.maximum(y, 1.0)
        rows.append({
            "column": str(column),
            "correlation": float(np.corrcoef(x, y)[0, 1]),
            "median_relative_difference": float(np.median(relative)),
            "p95_relative_difference": float(np.quantile(relative, 0.95)),
            "exact_sum_match_fraction": float(np.mean(x == y)),
        })
    return sorted(rows, key=lambda r: r["correlation"], reverse=True)


def recover_one(job):
    name, source_path, target_path = job["name"], job["source"], job["target"]
    print(f"\n--- {name} ---", flush=True)
    if not source_path.exists():
        raise FileNotFoundError(f"Original source missing: {source_path}")
    if not target_path.exists():
        raise FileNotFoundError(f"Normalized file missing: {target_path}")

    source = sc.read_h5ad(source_path)
    normalized = sc.read_h5ad(target_path)

    if "counts" in normalized.layers:
        print("Counts layer already exists; leaving file unchanged.", flush=True)
        return {"status": "ALREADY_PRESENT", "shape": list(normalized.shape)}

    if source.raw is None:
        raise RuntimeError(f"{name}: source has no .raw matrix; refusing to guess.")
    raw = source.raw.X

    # Validate exact dimensions and feature/cell order before attaching the matrix.
    if raw.shape != normalized.shape:
        raise RuntimeError(f"{name}: .raw.X shape {raw.shape} != normalized shape {normalized.shape}.")
    if not source.obs_names.equals(normalized.obs_names):
        raise RuntimeError(f"{name}: cell names/order differ.")
    if not source.raw.var_names.equals(normalized.var_names):
        raise RuntimeError(f"{name}: gene names/order differ.")

    values = matrix_values(raw)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values < 0):
        raise RuntimeError(f"{name}: .raw.X has empty, non-finite, or negative values.")

    deviations = np.abs(values.astype(np.float64) - np.rint(values.astype(np.float64)))
    max_dev = float(deviations.max(initial=0))
    if max_dev > 1e-6:
        raise RuntimeError(
            f"{name}: .raw.X is not integer-valued (max deviation {max_dev:.8g}); "
            "nothing was written."
        )

    # Keep sparse matrices sparse and use int32 to limit disk/memory use.
    if sparse.issparse(raw):
        counts = raw.tocsr(copy=True)
        counts.data = np.rint(counts.data).astype(np.int32)
        counts.eliminate_zeros()
    else:
        counts = sparse.csr_matrix(np.rint(np.asarray(raw)).astype(np.int32))

    comparisons = metadata_comparisons(source.obs, row_sums(counts))
    best = comparisons[0] if comparisons else None

    # Metadata is diagnostic only: source matrix integer-ness and exact alignment
    # are the recovery gates. Metadata differences are retained in the report.
    normalized.layers["counts"] = counts
    temp = target_path.with_name(target_path.stem + "_counts_recovery.tmp.h5ad")
    try:
        normalized.write_h5ad(temp, compression="gzip")
        check = sc.read_h5ad(temp, backed="r")
        valid = (
            check.shape == normalized.shape
            and "counts" in check.layers
            and check.layers["counts"].shape == normalized.shape
        )
        check.file.close()
        if not valid:
            raise RuntimeError(f"{name}: saved-file verification failed.")
        temp.replace(target_path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise

    result = {
        "status": "COUNTS_LAYER_ADDED_AND_FILE_REOPENED",
        "shape": list(counts.shape),
        "source_matrix": "original_source.raw.X",
        "max_deviation_from_integer": max_dev,
        "metadata_comparisons_ranked_by_correlation": comparisons[:8],
        "interpretation": (
            "Integer-valued source expression matrix aligned to normalized X and attached "
            "as layers['counts']. Cell-level metadata comparisons are reported as diagnostics; "
            "they are not treated as exact equality requirements."
        ),
    }
    if best:
        result["best_metadata_match"] = best
    print(f"{name}: counts layer added and saved file reopened successfully.", flush=True)
    if best:
        print(
            f"Best metadata comparison: {best['column']} "
            f"(correlation={best['correlation']:.9f}, "
            f"p95 relative difference={best['p95_relative_difference']:.4%})",
            flush=True,
        )
    return result


def main():
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for job in JOBS:
        results[job["name"]] = recover_one(job)

    report = {
        "task": "Combined Breast and Colorectal counts-layer recovery",
        "normalized_expression_X_preserved": True,
        "original_source_files_modified": False,
        "datasets": results,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nCOMBINED RECOVERY COMPLETE")
    print(json.dumps(report, indent=2))
    print(f"\nReport: {REPORT}")


if __name__ == "__main__":
    main()
