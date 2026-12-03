from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
import json
import warnings
from scipy.sparse import issparse

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver": ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad",
    "Breast": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}

OUTPUT = ROOT / "results/qc"
OUTPUT.mkdir(parents=True, exist_ok=True)


def calculate_qc(matrix, gene_names):
    n_cells, n_genes = matrix.shape

    total_counts = np.zeros(n_cells)
    detected_genes = np.zeros(n_cells, dtype=int)
    mitochondrial_counts = np.zeros(n_cells)

    mito_mask = np.array([
        str(gene).upper().startswith("MT-")
        for gene in gene_names
    ])

    for start in range(0, n_cells, 200):
        end = min(start + 200, n_cells)
        batch = matrix[start:end, :]

        if issparse(batch):
            total_counts[start:end] = np.asarray(
                batch.sum(axis=1)
            ).ravel()

            detected_genes[start:end] = np.asarray(
                (batch > 0).sum(axis=1)
            ).ravel()

            if mito_mask.any():
                mitochondrial_counts[start:end] = np.asarray(
                    batch[:, mito_mask].sum(axis=1)
                ).ravel()

        else:
            batch = np.asarray(batch)
            total_counts[start:end] = batch.sum(axis=1)
            detected_genes[start:end] = (batch > 0).sum(axis=1)

            if mito_mask.any():
                mitochondrial_counts[start:end] = (
                    batch[:, mito_mask].sum(axis=1)
                )

    mito_percentage = np.divide(
        mitochondrial_counts,
        total_counts,
        out=np.zeros_like(total_counts),
        where=total_counts != 0
    ) * 100

    gene_detected_cells = np.zeros(n_genes, dtype=int)

    for start in range(0, n_cells, 200):
        end = min(start + 200, n_cells)
        batch = matrix[start:end, :]

        if issparse(batch):
            gene_detected_cells += np.asarray(
                (batch > 0).sum(axis=0)
            ).ravel()
        else:
            gene_detected_cells += (
                np.asarray(batch) > 0
            ).sum(axis=0)

    return {
        "total_counts": total_counts,
        "detected_genes": detected_genes,
        "mitochondrial_percentage": mito_percentage,
        "gene_detected_cells": gene_detected_cells
    }


def summarize(values):
    return {
        "minimum": float(np.min(values)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "maximum": float(np.max(values))
    }


results = {}

print("\nBSPAI - COMBINED QUALITY CONTROL")
print("=" * 55)

for name, path in DATASETS.items():
    print(f"\nDataset: {name}")
    data = None

    try:
        data = ad.read_h5ad(path, backed="r")

        # Use the main matrix for QC only after interpreting
        # its expression format; do not filter automatically.
        qc = calculate_qc(data.X, data.var_names)

        results[name] = {
            "cells": int(data.n_obs),
            "genes": int(data.n_vars),
            "total_counts": summarize(qc["total_counts"]),
            "detected_genes_per_cell": summarize(
                qc["detected_genes"]
            ),
            "mitochondrial_percentage": summarize(
                qc["mitochondrial_percentage"]
            ),
            "genes_detected_in_cells": summarize(
                qc["gene_detected_cells"]
            ),
            "cells_with_zero_counts": int(
                np.sum(qc["total_counts"] == 0)
            ),
            "genes_detected_in_fewer_than_3_cells": int(
                np.sum(qc["gene_detected_cells"] < 3)
            ),
            "mitochondrial_genes_found": int(
                np.sum([
                    str(g).upper().startswith("MT-")
                    for g in data.var_names
                ])
            ),
            "status": "SUCCESS"
        }

        print("Cells:", data.n_obs)
        print("Genes:", data.n_vars)
        print("Median total counts:",
              results[name]["total_counts"]["median"])
        print("Median detected genes:",
              results[name]["detected_genes_per_cell"]["median"])
        print("Median mitochondrial %:",
              results[name]["mitochondrial_percentage"]["median"])
        print("STATUS: SUCCESS")

    except Exception as error:
        results[name] = {
            "status": "FAILED",
            "error": str(error)
        }
        print("ERROR:", error)

    finally:
        if data is not None:
            data.file.close()


report = OUTPUT / "combined_qc_report.json"
report.write_text(json.dumps(results, indent=4), encoding="utf-8")

print("\n" + "=" * 55)
print("QC ANALYSIS COMPLETED")
print("Successful:", sum(
    x["status"] == "SUCCESS" for x in results.values()
))
print("Failed:", sum(
    x["status"] == "FAILED" for x in results.values()
))
print("Report:", report)
