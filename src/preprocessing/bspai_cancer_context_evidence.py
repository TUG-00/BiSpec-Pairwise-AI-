from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results" / "biological_features" / "candidate_targets"
OUT = ROOT / "results" / "biological_evidence" / "cancer_context"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "liver": BASE / "liver_candidate_target_expression.csv",
    "breast": BASE / "breast_candidate_target_expression.csv",
    "colorectal": BASE / "colorectal_candidate_target_expression.csv",
}

def load_file(path, dataset):
    if not path.exists():
        raise FileNotFoundError(f"Missing {dataset} candidate expression file: {path}")
    df = pd.read_csv(path)
    required = {
        "gene", "group_column", "group", "n_cells",
        "mean_log1p_expression", "pct_cells_expressing"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{dataset} file is missing columns: {sorted(missing)}")
    df["gene"] = df["gene"].astype(str).str.upper()
    df["group"] = df["group"].astype(str)
    return df

def write_liver(df):
    sub = df[df["group_column"] == "NormalvsTumor"].copy()
    if sub.empty:
        return None, "No NormalvsTumor grouping found."
    # Preserve original labels. T/N interpretation is not silently assumed.
    out = sub[[
        "gene", "group", "n_cells", "mean_log1p_expression",
        "pct_cells_expressing"
    ]].copy()
    out["metadata_label_interpretation"] = out["group"].map({
        "T": "provisionally_tumor_label_requires_source_confirmation",
        "N": "provisionally_normal_label_requires_source_confirmation",
    }).fillna("uninterpreted_source_label")
    pivot = out.pivot(index="gene", columns="group", values="mean_log1p_expression")
    pct_pivot = out.pivot(index="gene", columns="group", values="pct_cells_expressing")
    # Only calculate a T-N contrast if both labels are present; retain provisional status.
    if "T" in pivot.columns and "N" in pivot.columns:
        contrast = pd.DataFrame({
            "gene": pivot.index,
            "mean_expression_T_minus_N_provisional": (pivot["T"] - pivot["N"]).values,
            "pct_expressing_T_minus_N_provisional": (
                pct_pivot["T"] - pct_pivot["N"]
            ).values,
            "contrast_status": "provisional_until_T_N_coding_verified",
        })
    else:
        contrast = pd.DataFrame(columns=[
            "gene", "mean_expression_T_minus_N_provisional",
            "pct_expressing_T_minus_N_provisional", "contrast_status"
        ])
    return (out, contrast), (
        "T/N labels are retained verbatim. Any T-minus-N contrast is provisional "
        "until the original dataset documentation confirms the coding."
    )

def main():
    report = {
        "status": "COMPLETED",
        "purpose": "Summarize measured candidate-target expression in available cancer-context groups.",
        "datasets": {},
        "critical_limits": [
            "This stage reuses descriptive RNA expression summaries; it does not perform statistical differential-expression testing.",
            "RNA expression does not prove cell-surface protein abundance, extracellular accessibility, or therapeutic suitability.",
            "The breast dataset has no identified normal-control group; its compartments and cell types are not normal controls.",
            "The colorectal dataset contains one patient; primary/metastatic comparisons are descriptive and not generalizable.",
            "Liver T/N labels are not interpreted as tumor/normal until verified against the source study documentation.",
            "Normal-tissue safety cannot be established from these three datasets. External normal-tissue reference data and protein-level evidence are required.",
            "Do not treat these summaries as pairwise efficacy labels or model-training labels."
        ],
    }

    # Liver
    liver = load_file(FILES["liver"], "liver")
    liver_result, liver_note = write_liver(liver)
    if liver_result is not None:
        liver_groups, liver_contrast = liver_result
        liver_groups.to_csv(OUT / "liver_candidate_expression_by_T_N_label.csv", index=False)
        liver_contrast.to_csv(OUT / "liver_provisional_T_minus_N_contrasts.csv", index=False)
        liver_group_counts = (
            liver_groups[["group", "n_cells"]].drop_duplicates().to_dict("records")
        )
    else:
        liver_group_counts = []
    report["datasets"]["liver"] = {
        "status": "COMPLETED",
        "grouping_used": "NormalvsTumor",
        "group_counts": liver_group_counts,
        "interpretation": liver_note,
        "files": [
            str(OUT / "liver_candidate_expression_by_T_N_label.csv"),
            str(OUT / "liver_provisional_T_minus_N_contrasts.csv"),
        ],
    }

    # Breast: summarize author cell types and compartments, without labeling non-malignant
    # compartments as normal tissue.
    breast = load_file(FILES["breast"], "breast")
    breast_out = breast[breast["group_column"].isin(["author_cell_type", "compartments"])].copy()
    breast_out["context_note"] = np.where(
        breast_out["group_column"].eq("compartments") &
        breast_out["group"].str.lower().eq("malignant"),
        "malignant_compartment",
        "cancer_cohort_cell_type_or_compartment_not_a_normal_control"
    )
    breast_out.to_csv(OUT / "breast_candidate_expression_by_cell_context.csv", index=False)
    report["datasets"]["breast"] = {
        "status": "COMPLETED",
        "groupings_used": sorted(breast_out["group_column"].unique().tolist()),
        "group_counts": (
            breast_out[["group_column", "group", "n_cells"]]
            .drop_duplicates().to_dict("records")
        ),
        "interpretation": "Cell-type and compartment expression within a cancer cohort; no tumor-versus-normal contrast.",
        "file": str(OUT / "breast_candidate_expression_by_cell_context.csv"),
    }

    # Colorectal: primary/metastasis only; small single-patient descriptive cohort.
    crc = load_file(FILES["colorectal"], "colorectal")
    crc_out = crc[crc["group_column"] == "Sample Type"].copy()
    crc_out.to_csv(OUT / "colorectal_candidate_expression_primary_metastasis.csv", index=False)
    report["datasets"]["colorectal"] = {
        "status": "COMPLETED",
        "grouping_used": "Sample Type",
        "group_counts": (
            crc_out[["group", "n_cells"]].drop_duplicates().to_dict("records")
        ),
        "interpretation": "Descriptive primary/metastasis expression comparison in a single-patient dataset.",
        "file": str(OUT / "colorectal_candidate_expression_primary_metastasis.csv"),
    }

    # Safety evidence is explicitly marked unavailable rather than inferred.
    safety = pd.DataFrame([
        {
            "dataset": d,
            "normal_tissue_safety_evidence_from_current_dataset": "NOT_ESTABLISHED",
            "reason": reason,
            "required_next_evidence": "Independent normal-tissue RNA/protein reference and cell-surface localization evidence",
        }
        for d, reason in [
            ("liver", "Contains a source-labeled N group, but T/N coding and tissue composition require validation; this is not a comprehensive normal-organ atlas."),
            ("breast", "No normal-control group identified; non-malignant compartments are from a cancer cohort."),
            ("colorectal", "All cells are tumor cells; no healthy control group and only one patient."),
        ]
    ])
    safety.to_csv(OUT / "normal_tissue_safety_evidence_gaps.csv", index=False)

    report["normal_tissue_safety"] = {
        "status": "NOT_ESTABLISHED_FROM_CURRENT_DATASETS",
        "file": str(OUT / "normal_tissue_safety_evidence_gaps.csv"),
    }

    report_path = OUT / "cancer_context_evidence_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\nCANCER-CONTEXT EXPRESSION EVIDENCE FINISHED")
    for name, item in report["datasets"].items():
        print(f"{name.title()}: {item['status']}")
    print("Normal-tissue safety: NOT ESTABLISHED from current datasets")
    print(f"Output folder: {OUT}")
    print(f"Report: {report_path}")

if __name__ == "__main__":
    main()
