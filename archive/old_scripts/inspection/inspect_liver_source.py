from pathlib import Path
import json
import anndata as ad

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "raw" / "GSE156625_HCCscanpyobj.h5ad"
OUTPUT_FILE = ROOT / "results" / "inspection" / "liver_source_inspection.json"

print("Inspecting original HCC dataset...")

adata = ad.read_h5ad(INPUT_FILE, backed="r")

report = {
    "dataset": "GSE156625_HCC",
    "cells": int(adata.n_obs),
    "main_matrix_genes": int(adata.n_vars),
    "main_matrix_shape": list(adata.shape),
    "main_gene_names_unique": bool(adata.var_names.is_unique),
    "main_gene_name_examples": [str(x) for x in adata.var_names[:10]],
    "main_var_columns": list(adata.var.columns),
    "raw_available": adata.raw is not None
}

if "gene_ids" in adata.var.columns:
    report["main_gene_id_nonmissing"] = int(
        adata.var["gene_ids"].notna().sum()
    )

if adata.raw is not None:
    report["raw_genes"] = int(adata.raw.n_vars)
    report["raw_shape"] = list(adata.raw.shape)
    report["raw_gene_names_unique"] = bool(
        adata.raw.var_names.is_unique
    )
    report["raw_gene_name_examples"] = [
        str(x) for x in adata.raw.var_names[:10]
    ]
    report["raw_var_columns"] = list(adata.raw.var.columns)

    if "gene_ids" in adata.raw.var.columns:
        report["raw_gene_id_nonmissing"] = int(
            adata.raw.var["gene_ids"].notna().sum()
        )

adata.file.close()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE.write_text(json.dumps(report, indent=4), encoding="utf-8")

print("\nINSPECTION RESULTS")
print(json.dumps(report, indent=4))
print("\nReport saved:", OUTPUT_FILE)