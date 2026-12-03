from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "biological_features"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "Liver": {
        "path": ROOT / "data/processed/harmonized/liver_common_genes.h5ad",
        "groups": ["NormalvsTumor", "patientno"],
    },
    "Breast": {
        "path": ROOT / "data/processed/harmonized/breast_common_genes.h5ad",
        "groups": ["author_cell_type", "compartments"],
    },
    "Colorectal": {
        "path": ROOT / "data/processed/harmonized/colorectal_common_genes.h5ad",
        "groups": ["Sample Type"],
    },
}

CHUNK_SIZE = 2000
POSITIVE_THRESHOLD = 0.0  # normalized log1p expression > 0 means detected


def matrix_sum_and_detected(x):
    """Return per-gene expression sums and number of detected cells."""
    if sparse.issparse(x):
        sums = np.asarray(x.sum(axis=0)).ravel()
        detected = np.asarray((x > POSITIVE_THRESHOLD).sum(axis=0)).ravel()
    else:
        arr = np.asarray(x)
        sums = arr.sum(axis=0)
        detected = (arr > POSITIVE_THRESHOLD).sum(axis=0)
    return sums.astype(np.float64), detected.astype(np.int64)


def process_dataset(name, config):
    path = config["path"]
    print("\n" + "=" * 72)
    print(f"{name}: {path}")

    if not path.exists():
        print("ERROR: input file not found")
        return {"status": "MISSING_FILE", "path": str(path)}

    adata = ad.read_h5ad(path, backed="r")
    try:
        genes = adata.var_names.astype(str).to_numpy()
        n_cells, n_genes = adata.n_obs, adata.n_vars
        obs = adata.obs.copy()

        valid_groups = []
        for col in config["groups"]:
            if col in obs.columns and obs[col].nunique(dropna=True) > 1:
                valid_groups.append(col)
            else:
                print(f"Skipping group column '{col}': missing or only one value")

        if not valid_groups:
            return {
                "status": "NO_VALID_GROUPS",
                "n_cells": int(n_cells),
                "n_genes": int(n_genes),
            }

        # Build masks and accumulators for each valid grouping.
        jobs = []
        for col in valid_groups:
            values = obs[col].astype("string").fillna("Unknown").astype(str).to_numpy()
            for label in pd.unique(values):
                mask = values == label
                if mask.sum() == 0:
                    continue
                jobs.append({
                    "column": col,
                    "label": str(label),
                    "mask": mask,
                    "n_cells": int(mask.sum()),
                    "sum": np.zeros(n_genes, dtype=np.float64),
                    "detected": np.zeros(n_genes, dtype=np.int64),
                })

        print(f"Cells: {n_cells:,}; genes: {n_genes:,}; groups: {len(jobs)}")
        # Stream expression matrix in row chunks to avoid loading the full matrix.
        for start in range(0, n_cells, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, n_cells)
            x_chunk = adata.X[start:end]
            for job in jobs:
                local_mask = job["mask"][start:end]
                if not local_mask.any():
                    continue
                x_group = x_chunk[local_mask]
                sums, detected = matrix_sum_and_detected(x_group)
                job["sum"] += sums
                job["detected"] += detected

            print(f"\rProcessed {end:,}/{n_cells:,} cells", end="", flush=True)
        print()

        rows = []
        for job in jobs:
            denom = job["n_cells"]
            means = job["sum"] / denom
            pct = 100.0 * job["detected"] / denom
            for i, gene in enumerate(genes):
                rows.append({
                    "dataset": name,
                    "group_column": job["column"],
                    "group": job["label"],
                    "gene": gene,
                    "n_cells": denom,
                    "mean_log1p_expression": float(means[i]),
                    "pct_cells_expressing": float(pct[i]),
                })

        result_df = pd.DataFrame(rows)
        output_file = OUT / f"{name.lower()}_gene_expression_features.csv"
        result_df.to_csv(output_file, index=False)

        print(f"Saved: {output_file}")
        print(f"Feature rows: {len(result_df):,}")

        return {
            "status": "COMPLETED",
            "n_cells": int(n_cells),
            "n_genes": int(n_genes),
            "group_columns": valid_groups,
            "groups_processed": [
                {
                    "column": job["column"],
                    "group": job["label"],
                    "n_cells": job["n_cells"],
                }
                for job in jobs
            ],
            "output_file": str(output_file),
            "feature_rows": int(len(result_df)),
            "expression_definition": "Mean of normalized log1p expression across cells in group.",
            "detection_definition": "Percentage of cells with normalized log1p expression > 0.",
        }
    finally:
        adata.file.close()


def main():
    report = {
        "status": "COMPLETED_WITH_DATASET_LEVEL_RESULTS",
        "method": {
            "input": "Harmonized AnnData files",
            "matrix_used": "adata.X (normalized log1p expression)",
            "chunk_size_cells": CHUNK_SIZE,
            "features": [
                "mean_log1p_expression",
                "pct_cells_expressing",
            ],
            "important_note": (
                "These are descriptive expression features, not differential "
                "expression statistics or validated target-pair scores. "
                "Group labels are used only where present in the source metadata."
            ),
        },
        "datasets": {},
    }

    for name, config in DATASETS.items():
        report["datasets"][name] = process_dataset(name, config)

    report_path = OUT / "gene_expression_feature_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("GENE-LEVEL BIOLOGICAL FEATURE EXTRACTION FINISHED")
    print(f"Report: {report_path}")
    print("Original AnnData files were opened read-only and not modified.")


if __name__ == "__main__":
    main()
