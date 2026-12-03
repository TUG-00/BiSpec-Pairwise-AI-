from pathlib import Path
import json
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "biological_features" / "pairwise_coexpression"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "liver": {
        "path": ROOT / "data/processed/harmonized/liver_common_genes.h5ad",
        "groups": ["NormalvsTumor", "patientno"],
    },
    "breast": {
        "path": ROOT / "data/processed/harmonized/breast_common_genes.h5ad",
        "groups": ["author_cell_type", "compartments"],
    },
    "colorectal": {
        "path": ROOT / "data/processed/harmonized/colorectal_common_genes.h5ad",
        "groups": ["Sample Type"],
    },
}

CANDIDATE_FILE = (
    ROOT / "results/biological_features/candidate_targets/literature_candidate_panel.csv"
)
CHUNK_SIZE = 2000
POSITIVE_THRESHOLD = 0.0


def load_candidates():
    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(
            f"Candidate panel not found: {CANDIDATE_FILE}\n"
            "Run bspai_build_candidate_target_panel.py first."
        )
    panel = pd.read_csv(CANDIDATE_FILE)
    return sorted(panel["gene"].astype(str).str.upper().unique())


def boolean_matrix(x):
    """Return sparse/dense boolean expression matrix for candidate genes."""
    if sparse.issparse(x):
        result = x > POSITIVE_THRESHOLD
        return result.astype(np.int32).tocsr()
    return np.asarray(x) > POSITIVE_THRESHOLD


def process_dataset(name, config, candidates):
    path = config["path"]
    print("\n" + "=" * 72)
    print(f"{name.upper()}: {path}")

    if not path.exists():
        print("ERROR: harmonized AnnData file not found")
        return {"status": "MISSING_FILE", "path": str(path)}

    adata = ad.read_h5ad(path, backed="r")
    try:
        gene_names = adata.var_names.astype(str).str.upper()
        gene_to_idx = {gene: i for i, gene in enumerate(gene_names)}
        present = [g for g in candidates if g in gene_to_idx]
        missing = [g for g in candidates if g not in gene_to_idx]

        if len(present) < 2:
            return {
                "status": "INSUFFICIENT_CANDIDATE_GENES",
                "present": present,
                "missing": missing,
            }

        gene_indices = np.array([gene_to_idx[g] for g in present], dtype=int)
        n_cells = int(adata.n_obs)
        obs = adata.obs.copy()

        valid_groups = [
            col for col in config["groups"]
            if col in obs.columns and obs[col].nunique(dropna=True) > 1
        ]
        if not valid_groups:
            return {
                "status": "NO_VALID_GROUP_COLUMNS",
                "present": present,
                "missing": missing,
            }

        jobs = []
        for col in valid_groups:
            values = obs[col].astype("string").fillna("Unknown").astype(str).to_numpy()
            for label in pd.unique(values):
                mask = values == label
                if mask.any():
                    jobs.append({
                        "column": col,
                        "label": str(label),
                        "mask": mask,
                        "n_cells": int(mask.sum()),
                        "positive": np.zeros(len(present), dtype=np.int64),
                        "both": np.zeros((len(present), len(present)), dtype=np.int64),
                    })

        print(
            f"Cells: {n_cells:,}; candidate genes present: {len(present)}/"
            f"{len(candidates)}; groups: {len(jobs)}"
        )

        for start in range(0, n_cells, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, n_cells)
            x_chunk = adata.X[start:end, gene_indices]
            for job in jobs:
                local_mask = job["mask"][start:end]
                if not local_mask.any():
                    continue
                x_group = x_chunk[local_mask]
                detected = boolean_matrix(x_group)

                if sparse.issparse(detected):
                    job["positive"] += np.asarray(detected.sum(axis=0)).ravel().astype(np.int64)
                    pair_counts = (detected.T @ detected).toarray()
                else:
                    detected = np.asarray(detected, dtype=np.int32)
                    job["positive"] += detected.sum(axis=0).astype(np.int64)
                    pair_counts = detected.T @ detected

                job["both"] += np.asarray(pair_counts, dtype=np.int64)

            print(f"\rProcessed {end:,}/{n_cells:,} cells", end="", flush=True)
        print()

        rows = []
        for job in jobs:
            n = job["n_cells"]
            pos = job["positive"]
            both = job["both"]

            for i in range(len(present)):
                for j in range(i + 1, len(present)):
                    a, b = present[i], present[j]
                    double_pos = int(both[i, j])
                    a_pos = int(pos[i])
                    b_pos = int(pos[j])
                    a_only = a_pos - double_pos
                    b_only = b_pos - double_pos
                    neither = n - double_pos - a_only - b_only

                    rows.append({
                        "dataset": name,
                        "group_column": job["column"],
                        "group": job["label"],
                        "target_A": a,
                        "target_B": b,
                        "n_cells": n,
                        "target_A_positive_cells": a_pos,
                        "target_B_positive_cells": b_pos,
                        "double_positive_cells": double_pos,
                        "A_only_cells": a_only,
                        "B_only_cells": b_only,
                        "neither_cells": neither,
                        "double_positive_pct": 100.0 * double_pos / n,
                        "A_only_pct": 100.0 * a_only / n,
                        "B_only_pct": 100.0 * b_only / n,
                        "neither_pct": 100.0 * neither / n,
                        "jaccard_coexpression": (
                            double_pos / (a_pos + b_pos - double_pos)
                            if (a_pos + b_pos - double_pos) else 0.0
                        ),
                    })

        result = pd.DataFrame(rows)
        out_file = OUT / f"{name}_pairwise_coexpression.csv"
        result.to_csv(out_file, index=False)

        print(f"Saved: {out_file}")
        print(f"Pair/group rows: {len(result):,}")

        return {
            "status": "COMPLETED",
            "n_cells": n_cells,
            "candidate_genes_present": present,
            "candidate_genes_missing": missing,
            "n_candidate_genes_present": len(present),
            "n_pairs": len(present) * (len(present) - 1) // 2,
            "group_columns": valid_groups,
            "n_group_definitions": len(jobs),
            "output_file": str(out_file),
            "rows": int(len(result)),
            "metric_definitions": {
                "double_positive_pct": "Percentage of cells expressing both genes (normalized log1p X > 0).",
                "A_only_pct": "Percentage expressing A but not B.",
                "B_only_pct": "Percentage expressing B but not A.",
                "neither_pct": "Percentage expressing neither gene.",
                "jaccard_coexpression": "Double-positive cells divided by cells expressing at least one of the pair.",
            },
        }
    finally:
        adata.file.close()


def main():
    candidates = load_candidates()
    report = {
        "status": "COMPLETED_WITH_DATASET_RESULTS",
        "candidate_panel_file": str(CANDIDATE_FILE),
        "candidate_panel_size": len(candidates),
        "method": {
            "expression_matrix": "adata.X normalized log1p expression",
            "positive_definition": "Expression > 0",
            "processing": "Read-only, row-chunked calculation",
            "pairs": "All unordered pairs among candidate genes present in each dataset",
            "interpretation": (
                "Descriptive RNA co-detection only. Does not prove protein co-localization, "
                "surface accessibility, binding, safety, efficacy, or clinical suitability."
            ),
        },
        "datasets": {},
    }

    for name, config in DATASETS.items():
        report["datasets"][name] = process_dataset(name, config, candidates)

    report_path = OUT / "pairwise_coexpression_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\nPAIRWISE CO-EXPRESSION ANALYSIS FINISHED")
    print(f"Report: {report_path}")
    print("No efficacy labels, pairwise training labels, or model scores were generated.")


if __name__ == "__main__":
    main()
