import json
import gzip
import tarfile
from pathlib import Path

import numpy as np
import scanpy as sc

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

REPORT = RESULTS / "complete_dataset_inspection.json"


def load_json(filename):
    path = RESULTS / filename
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": str(exc)}


def inspect_tar(dataset, filename):
    path = RAW / filename
    result = {"dataset": dataset, "archive_exists": path.exists()}

    if not path.exists():
        result["error"] = f"Archive not found: {path}"
        return result

    result["archive_size_gb"] = round(path.stat().st_size / 1e9, 3)

    try:
        with tarfile.open(path, "r:*") as archive:
            members = [m for m in archive.getmembers() if m.isfile()]
            matrices = [
    m for m in members
    if Path(m.name).name.lower().endswith(
        ("matrix.mtx", "matrix.mtx.gz")
    )
]

          

            result.update({
                "total_files": len(members),
                "matrix_files": len(matrices),
                "barcode_files": sum(
                    "barcodes.tsv" in Path(m.name).name.lower()
                    for m in members
                ),
                "feature_files": sum(
                    any(x in Path(m.name).name.lower()
                        for x in ("features.tsv", "genes.tsv"))
                    for m in members
                ),
                "other_files": [
                    m.name for m in members
                    if not any(
                        x in Path(m.name).name.lower()
                        for x in (
                            "matrix.mtx", "barcodes.tsv",
                            "features.tsv", "genes.tsv"
                        )
                    )
                ][:50],
                "representative_samples": [],
            })

            for member in matrices[:2]:
                raw = archive.extractfile(member)
                if raw is None:
                    continue

                with raw:
                    if member.name.lower().endswith(".gz"):
                        with gzip.GzipFile(fileobj=raw, mode="rb") as stream:
                            sample = inspect_matrix_stream(stream, member.name)
                    else:
                        sample = inspect_matrix_stream(raw, member.name)

                result["representative_samples"].append(sample)

    except Exception as exc:
        result["inspection_error"] = repr(exc)

    return result


def inspect_matrix_stream(stream, filename):
    header = stream.readline().decode("utf-8", errors="replace").strip()
    line = stream.readline().decode("utf-8", errors="replace").strip()

    while line.startswith("%"):
        line = stream.readline().decode("utf-8", errors="replace").strip()

    dimensions = [int(v) for v in line.split()]
    if len(dimensions) != 3:
        raise ValueError(f"Invalid MatrixMarket dimensions: {line}")

    genes, cells, nnz = dimensions
    values = []
    malformed = 0

    for _ in range(min(nnz, 100_000)):
        line = stream.readline()
        if not line:
            break
        try:
            values.append(float(line.split()[-1]))
        except (ValueError, IndexError):
            malformed += 1

    arr = np.asarray(values, dtype=np.float64)

    return {
        "matrix_file": filename,
        "header": header,
        "genes": genes,
        "cells": cells,
        "declared_nonzero_entries": nnz,
        "values_examined": int(arr.size),
        "malformed_entries": malformed,
        "all_finite": bool(np.isfinite(arr).all()),
        "minimum_sampled_value": float(arr.min()) if arr.size else None,
        "maximum_sampled_value": float(arr.max()) if arr.size else None,
        "integer_like": bool(np.allclose(arr, np.round(arr))) if arr.size else None,
    }


def inspect_hcc():
    path = RAW / "GSE156625_HCCscanpyobj.h5ad"
    result = {"dataset": "GSE156625", "file_exists": path.exists()}

    if not path.exists():
        return result

    result["file_size_gb"] = round(path.stat().st_size / 1e9, 3)

    adata = None
    try:
        adata = sc.read_h5ad(path, backed="r")

        result.update({
            "cells": int(adata.n_obs),
            "genes": int(adata.n_vars),
            "obs_columns": list(adata.obs.columns),
            "var_columns": list(adata.var.columns),
            "duplicate_gene_names": int(adata.var_names.duplicated().sum()),
            "raw_available": adata.raw is not None,
            "layers": list(adata.layers.keys()),
            "metadata_missing_values": {
                str(col): int(adata.obs[col].isna().sum())
                for col in adata.obs.columns
            },
        })

        x = adata.X[:min(100, adata.n_obs), :min(100, adata.n_vars)]
        if hasattr(x, "toarray"):
            x = x.toarray()

        x = np.asarray(x, dtype=np.float64)

        result["expression_sample"] = {
            "all_finite": bool(np.isfinite(x).all()),
            "minimum": float(np.nanmin(x)),
            "maximum": float(np.nanmax(x)),
            "integer_like": bool(np.allclose(x, np.round(x), equal_nan=True)),
            "nan_count": int(np.isnan(x).sum()),
            "positive_infinity_count": int(np.isposinf(x).sum()),
            "negative_infinity_count": int(np.isneginf(x).sum()),
        }

        if adata.raw is not None:
            result["raw_shape"] = [
                int(adata.raw.n_obs), int(adata.raw.n_vars)
            ]

    except Exception as exc:
        result["inspection_error"] = repr(exc)

    finally:
        if adata is not None:
            adata.file.close()

    return result


def inspect_lung():
    source = RAW / "GSE131907_Lung_Cancer_normalized_log2TPM_matrix.rds.gz"
    temporary = RAW / "GSE131907_lung_temporary.rds"

    result = {
        "dataset": "GSE131907",
        "original_exists": source.exists(),
        "temporary_rds_exists": temporary.exists(),
        "previous_structure_report": load_json("lung_structure_inspection.json"),
        "inspection_limitation": (
            "Expression dimensions, genes, samples, and value distributions "
            "remain unverified. The 49 GB RDS was not loaded into RAM."
        ),
    }

    if source.exists():
        result["compressed_size_gb"] = round(source.stat().st_size / 1e9, 3)

    if temporary.exists():
        result["temporary_size_gb"] = round(temporary.stat().st_size / 1e9, 3)

    return result


def main():
    report = {
        "GSE164690": inspect_tar("GSE164690", "GSE164690_RAW.tar"),
        "GSE205013": inspect_tar("GSE205013", "GSE205013_RAW.tar"),
        "GSE156625": inspect_hcc(),
        "GSE131907": inspect_lung(),
        "previous_reports": {
            name: load_json(name)
            for name in [
                "gse164690_inspection.json",
                "gse205013_inspection.json",
                "hcc_expression_inspection.json",
                "hcc_values_inspection.json",
                "hcc_raw_inspection.json",
                "hcc_preprocessing_summary.json",
                "tar_value_validation.json",
            ]
        },
    }

    REPORT.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    print("INSPECTION COMPLETE")
    print("Report:", REPORT)

    for dataset in ("GSE164690", "GSE205013", "GSE156625", "GSE131907"):
        print(f"\n{dataset}")
        print(json.dumps(report[dataset], indent=2)[:1500])


if __name__ == "__main__":
    main()