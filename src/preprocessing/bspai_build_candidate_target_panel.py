from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "results" / "biological_features"
OUT_DIR = FEATURE_DIR / "candidate_targets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Literature-informed starting panel of named cell-surface / membrane-associated
# cancer targets. This is a candidate panel, NOT a validated target list.
# Source keys are documented in the report generated below.
PANEL = {
    "CD276": ("B7-H3", "pan-cancer / HCC", "surface-target literature"),
    "CEACAM5": ("CEA", "colorectal / GI", "GI target literature"),
    "CEACAM6": ("CD66c", "colorectal / GI", "GI target literature"),
    "CLDN6": ("Claudin-6", "solid tumors", "surface-target literature"),
    "EGFR": ("EGFR", "multiple solid tumors", "clinical surface-target literature"),
    "EPCAM": ("EpCAM", "adenocarcinomas / GI", "clinical surface-target literature"),
    "ERBB2": ("HER2", "breast / GI", "clinical surface-target literature"),
    "ERBB3": ("HER3", "breast / GI", "clinical surface-target literature"),
    "FAP": ("FAP", "tumor stroma / multiple solid tumors", "clinical surface-target literature"),
    "GPC3": ("Glypican-3", "HCC", "HCC bispecific target-pair study"),
    "GPNMB": ("GPNMB", "breast / colorectal and pan-cancer", "clinical surface-target literature"),
    "MET": ("c-MET", "HCC / colorectal / multiple solid tumors", "clinical surface-target literature"),
    "MUC1": ("MUC1", "GI / multiple solid tumors", "clinical target literature"),
    "MSLN": ("Mesothelin", "solid tumors", "clinical target literature"),
    "NECTIN4": ("Nectin-4", "breast / solid tumors", "clinical surface-target literature"),
    "PTK7": ("PTK7", "breast / GI / solid tumors", "clinical target literature"),
    "ROR1": ("ROR1", "solid tumors", "clinical target literature"),
    "SLC39A6": ("LIV-1", "breast / solid tumors", "clinical target literature"),
    "TACSTD2": ("TROP-2", "breast / colorectal / adenocarcinomas", "clinical surface-target literature"),
    "TFRC": ("CD71", "multiple solid tumors", "clinical target literature"),
}

DATASETS = {
    "liver": FEATURE_DIR / "liver_gene_expression_features.csv",
    "breast": FEATURE_DIR / "breast_gene_expression_features.csv",
    "colorectal": FEATURE_DIR / "colorectal_gene_expression_features.csv",
}

# Cancer relevance is a literature-informed prioritization tag, not a biological conclusion.
RELEVANCE = {
    "liver": {"CD276", "EGFR", "EPCAM", "ERBB2", "GPC3", "MET", "TACSTD2", "GPNMB"},
    "breast": {"CD276", "EGFR", "ERBB2", "ERBB3", "FAP", "GPNMB", "MET",
               "NECTIN4", "PTK7", "ROR1", "SLC39A6", "TACSTD2", "TFRC"},
    "colorectal": {"CD276", "CEACAM5", "CEACAM6", "EGFR", "EPCAM", "ERBB2",
                   "ERBB3", "FAP", "GPNMB", "MET", "MUC1", "MSLN", "PTK7",
                   "TACSTD2", "TFRC"},
}


def main():
    panel_rows = []
    for gene, (alias, context, evidence) in PANEL.items():
        panel_rows.append({
            "gene": gene,
            "protein_or_alias": alias,
            "literature_context": context,
            "evidence_category": evidence,
            "candidate_status": "literature_informed_candidate_not_validated",
        })
    pd.DataFrame(panel_rows).to_csv(OUT_DIR / "literature_candidate_panel.csv", index=False)

    report = {
        "status": "COMPLETED",
        "purpose": "Intersect a literature-informed membrane-target candidate panel with measured gene features.",
        "important_limitations": [
            "This is a starting shortlist, not an exhaustive cell-surface proteome.",
            "RNA expression does not prove cell-surface protein abundance or extracellular accessibility.",
            "Literature relevance does not establish suitability for bispecific pairing.",
            "Do not interpret a missing gene as biological absence; it may be absent from the measured feature set.",
            "The current colorectal dataset represents one patient and is descriptive only.",
            "The current breast dataset has no normal-control group.",
            "Liver tumor/normal comparisons remain subject to validation of the T/N metadata coding.",
        ],
        "sources": {
            "surface_targets_primary": "Clinical cell-surface targets in metastatic and primary solid cancers (JCI Insight; 2024), https://insight.jci.org/articles/view/183674",
            "surface_targets_review": "Pan-cancer analysis of tumor cell-surface targets (2022), https://pmc.ncbi.nlm.nih.gov/articles/PMC9688665/",
            "HCC_pair_example": "Computational discovery of co-expressed antigens as dual targeting candidates (2025), https://pmc.ncbi.nlm.nih.gov/articles/PMC11770384/",
            "clinical_target_context": "Antibody-drug conjugates in cancer therapy: mechanisms and clinical studies (2024), https://onlinelibrary.wiley.com/doi/10.1002/mco2.671",
        },
        "datasets": {},
    }

    for dataset, file_path in DATASETS.items():
        if not file_path.exists():
            report["datasets"][dataset] = {"status": "MISSING_FEATURE_FILE", "path": str(file_path)}
            continue

        df = pd.read_csv(file_path)
        df["gene"] = df["gene"].astype(str).str.upper()
        candidates = set(PANEL)
        present = candidates.intersection(set(df["gene"].unique()))
        absent = sorted(candidates - present)

        # Keep all grouping rows for candidate genes, retaining group-specific expression.
        out = df[df["gene"].isin(present)].copy()
        out["protein_or_alias"] = out["gene"].map({g: v[0] for g, v in PANEL.items()})
        out["literature_context"] = out["gene"].map({g: v[1] for g, v in PANEL.items()})
        out["cancer_relevance_tag"] = out["gene"].apply(
            lambda g: "literature_relevant_for_this_cancer" if g in RELEVANCE[dataset]
            else "cross_cancer_or_exploratory_candidate"
        )
        out.to_csv(OUT_DIR / f"{dataset}_candidate_target_expression.csv", index=False)

        # One compact summary row per candidate and grouping category.
        summary = (
            out.groupby(["gene", "group_column", "group"], as_index=False)
               .agg(n_cells=("n_cells", "first"),
                    mean_log1p_expression=("mean_log1p_expression", "first"),
                    pct_cells_expressing=("pct_cells_expressing", "first"))
        )
        summary.to_csv(OUT_DIR / f"{dataset}_candidate_target_summary.csv", index=False)

        report["datasets"][dataset] = {
            "status": "COMPLETED",
            "candidate_panel_size": len(PANEL),
            "genes_present": sorted(present),
            "genes_missing_from_measured_feature_set": absent,
            "n_candidates_present": len(present),
            "expression_file": str(OUT_DIR / f"{dataset}_candidate_target_expression.csv"),
            "summary_file": str(OUT_DIR / f"{dataset}_candidate_target_summary.csv"),
            "note": "Presence means the gene occurs in the harmonized feature table; it does not mean it is expressed or suitable as a target.",
        }

    report_path = OUT_DIR / "candidate_target_intersection_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\nCANDIDATE TARGET PANEL INTERSECTION FINISHED")
    for name, result in report["datasets"].items():
        if result.get("status") == "COMPLETED":
            print(f"{name.title()}: {result['n_candidates_present']}/{result['candidate_panel_size']} candidate genes found")
            print("  Present:", ", ".join(result["genes_present"]))
            print("  Missing:", ", ".join(result["genes_missing_from_measured_feature_set"]))
    print(f"\nOutputs: {OUT_DIR}")
    print(f"Report: {report_path}")
    print("No target pairs, efficacy labels, or model scores were generated.")


if __name__ == "__main__":
    main()
