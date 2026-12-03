from pathlib import Path
import json
import anndata as ad
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver Cancer": [
        ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad"
    ],
    "Breast Cancer": [
        ROOT / "backup_supplementary/breast_cancer.h5ad"
    ],
    "Colorectal Cancer": [
        ROOT / "backup_supplementary/colorectal_cancer.h5ad"
    ]
}

REPORT_DIR = ROOT / "results/inspection"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

results = []

print("\nBSPAI THREE-DATASET INSPECTION")
print("=" * 50)

for name, paths in DATASETS.items():
    for file in paths:
        print(f"\nDataset: {name}")

        if not file.exists():
            print("STATUS: FILE NOT FOUND")
            results.append({
                "dataset": name,
                "file": str(file),
                "status": "NOT FOUND"
            })
            continue

        data = None

        try:
            data = ad.read_h5ad(file, backed="r")

            result = {
                "dataset": name,
                "file": str(file),
                "cells": int(data.n_obs),
                "genes": int(data.n_vars),
                "unique_gene_names": bool(data.var_names.is_unique),
                "unique_cell_names": bool(data.obs_names.is_unique),
                "metadata_columns": list(data.obs.columns),
                "raw_shape": (
                    list(data.raw.shape)
                    if data.raw is not None else None
                ),
                "status": "SUCCESS"
            }

            results.append(result)

            print("Cells:", f"{data.n_obs:,}")
            print("Genes:", f"{data.n_vars:,}")
            print("Unique genes:", data.var_names.is_unique)
            print("Raw matrix:", result["raw_shape"])
            print("STATUS: SUCCESS")

        except Exception as error:
            results.append({
                "dataset": name,
                "file": str(file),
                "status": "FAILED",
                "error": str(error)
            })
            print("STATUS: FAILED")
            print(error)

        finally:
            if data is not None:
                data.file.close()

output = REPORT_DIR / "three_dataset_inspection.json"
output.write_text(
    json.dumps(results, indent=4),
    encoding="utf-8"
)

print("\n" + "=" * 50)
print("THREE-DATASET INSPECTION COMPLETED")
print("Successful:", sum(x["status"] == "SUCCESS" for x in results))
print("Missing:", sum(x["status"] == "NOT FOUND" for x in results))
print("Failed:", sum(x["status"] == "FAILED" for x in results))
print("Report:", output)
