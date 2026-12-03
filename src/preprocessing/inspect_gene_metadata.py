
from pathlib import Path
import anndata as ad
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver": ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad",
    "Breast": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}

OUTPUT = ROOT / "results/gene_metadata"
OUTPUT.mkdir(parents=True, exist_ok=True)

results = {}

print("\nBSPAI - GENE METADATA INSPECTION")
print("=" * 55)

for name, path in DATASETS.items():
    data = None

    try:
        data = ad.read_h5ad(path, backed="r")
        var = data.var

        columns = list(var.columns)
        gene_names = data.var_names.astype(str)

        mito_genes = [
            gene for gene in gene_names
            if gene.upper().startswith(("MT-", "MT.", "MT_"))
        ]

        results[name] = {
            "cells": int(data.n_obs),
            "genes": int(data.n_vars),
            "var_columns": columns,
            "gene_index_name": str(data.var_names.name),
            "gene_examples": gene_names[:15].tolist(),
            "mitochondrial_gene_count": len(mito_genes),
            "mitochondrial_examples": mito_genes[:15],
            "missing_values_per_column": {
                column: int(var[column].isna().sum())
                for column in columns
            },
            "duplicate_gene_names": int(
                gene_names.duplicated().sum()
            )
        }

        print(f"\n{name}")
        print("Gene columns:", columns)
        print("Gene examples:", gene_names[:8].tolist())
        print("Mitochondrial genes:", len(mito_genes))
        print("Duplicate gene names:",
              results[name]["duplicate_gene_names"])
        print("STATUS: SUCCESS")

    except Exception as error:
        results[name] = {
            "status": "FAILED",
            "error": str(error)
        }
        print(name, "ERROR:", error)

    finally:
        if data is not None:
            data.file.close()

report = OUTPUT / "combined_gene_metadata.json"
report.write_text(json.dumps(results, indent=4), encoding="utf-8")

print("\n" + "=" * 55)
print("INSPECTION COMPLETED")
print("Report:", report)
