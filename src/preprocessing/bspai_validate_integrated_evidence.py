from pathlib import Path
import json
import itertools
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "results/biological_evidence/"
    "integrated_pair_evidence/cancer_specific_integrated_pair_evidence.csv"
)

OUTPUT = ROOT / "results/biological_evidence/quality_control"
OUTPUT.mkdir(parents=True, exist_ok=True)

CANCERS = ["liver", "breast", "colorectal"]
EXPECTED_GENES = 17
EXPECTED_PAIRS = 136


def find_column(df, candidates):
    lookup = {str(c).lower(): c for c in df.columns}

    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def main():

    if not INPUT.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT}")

    df = pd.read_csv(INPUT, low_memory=False)

    required = ["cancer", "gene_a", "gene_b"]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["cancer"] = df["cancer"].astype(str).str.lower()
    df["gene_a"] = df["gene_a"].astype(str).str.upper()
    df["gene_b"] = df["gene_b"].astype(str).str.upper()

    report = {
        "status": "COMPLETED",
        "input_file": str(INPUT),
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "checks": {},
        "cancer_results": {},
        "warnings": [],
    }

    # -------------------------------------------------
    # CHECK 1: Candidate genes
    # -------------------------------------------------

    genes = sorted(
        set(df["gene_a"].unique()) |
        set(df["gene_b"].unique())
    )

    report["checks"]["candidate_gene_count"] = {
        "observed": len(genes),
        "expected": EXPECTED_GENES,
        "passed": len(genes) == EXPECTED_GENES,
        "genes": genes,
    }

    # -------------------------------------------------
    # CHECK 2: Unique unordered pairs per cancer
    # -------------------------------------------------

    pair_sets = {}

    for cancer in CANCERS:

        sub = df[df["cancer"] == cancer]

        pairs = set(
            tuple(sorted((a, b)))
            for a, b in zip(sub["gene_a"], sub["gene_b"])
            if a != b
        )

        pair_sets[cancer] = pairs

        report["cancer_results"][cancer] = {
            "total_rows": int(len(sub)),
            "unique_pairs": len(pairs),
            "expected_pairs": EXPECTED_PAIRS,
            "pair_count_passed": len(pairs) == EXPECTED_PAIRS,
            "missing_pairs": [],
            "unexpected_pairs": [],
        }

    # Compare pair coverage between cancers.

    if all(c in pair_sets for c in CANCERS):

        reference = pair_sets[CANCERS[0]]

        for cancer in CANCERS:

            missing_pairs = sorted(reference - pair_sets[cancer])
            unexpected_pairs = sorted(pair_sets[cancer] - reference)

            report["cancer_results"][cancer][
                "missing_pairs"
            ] = [list(x) for x in missing_pairs]

            report["cancer_results"][cancer][
                "unexpected_pairs"
            ] = [list(x) for x in unexpected_pairs]

    # -------------------------------------------------
    # CHECK 3: Self-pairs
    # -------------------------------------------------

    self_pairs = df[df["gene_a"] == df["gene_b"]]

    report["checks"]["self_pairs"] = {
        "count": int(len(self_pairs)),
        "passed": len(self_pairs) == 0,
    }

    # -------------------------------------------------
    # CHECK 4: Duplicate pair-context records
    # -------------------------------------------------

    duplicate_keys = ["cancer", "gene_a", "gene_b"]

    group_col = find_column(df, ["group_column"])
    group_value = find_column(df, ["group"])

    if group_col:
        duplicate_keys.append(group_col)

    if group_value:
        duplicate_keys.append(group_value)

    duplicates = df[df.duplicated(
        subset=duplicate_keys,
        keep=False
    )]

    duplicates.to_csv(
        OUTPUT / "duplicate_pair_context_records.csv",
        index=False
    )

    report["checks"]["duplicate_pair_context_records"] = {
        "count": int(len(duplicates)),
        "key_columns": duplicate_keys,
        "passed": len(duplicates) == 0,
    }

    # -------------------------------------------------
    # CHECK 5: STRING association coverage
    # -------------------------------------------------

    string_col = find_column(
        df,
        ["string_evidence_present"]
    )

    score_col = find_column(
        df,
        ["string_score"]
    )

    if string_col:

        string_present = (
            df[string_col]
            .astype(str)
            .str.lower()
            .isin(["true", "1", "yes"])
        )

        report["checks"]["string_evidence"] = {
            "records_with_association": int(string_present.sum()),
            "records_without_association": int(
                (~string_present).sum()
            ),
            "score_column_available": score_col is not None,
        }

        if score_col:
            scores = pd.to_numeric(
                df[score_col], errors="coerce"
            )

            report["checks"]["string_evidence"][
                "missing_scores"
            ] = int(scores.isna().sum())

    else:
        report["warnings"].append(
            "STRING evidence column was not found."
        )

    # -------------------------------------------------
    # CHECK 6: KEGG / GO evidence coverage
    # -------------------------------------------------

    enrichment_cols = [
        c for c in df.columns
        if "enrichment_term_count" in c.lower()
    ]

    report["checks"]["pathway_evidence"] = {
        "columns_found": enrichment_cols,
    }

    for column in enrichment_cols:

        values = pd.to_numeric(
            df[column], errors="coerce"
        )

        report["checks"]["pathway_evidence"][column] = {
            "non_missing": int(values.notna().sum()),
            "missing": int(values.isna().sum()),
        }

    if not enrichment_cols:
        report["warnings"].append(
            "No enrichment term-count columns were found."
        )

    # -------------------------------------------------
    # CHECK 7: Normal-tissue evidence coverage
    # -------------------------------------------------

    safety_cols = [
        c for c in df.columns
        if "_normal_" in c.lower()
    ]

    safety_report = {}

    for column in safety_cols:

        values = df[column]

        safety_report[column] = {
            "non_missing": int(values.notna().sum()),
            "missing": int(values.isna().sum()),
        }

    report["checks"]["normal_tissue_evidence"] = safety_report

    if not safety_cols:
        report["warnings"].append(
            "Normal-tissue evidence columns were not found."
        )

    # -------------------------------------------------
    # CHECK 8: Missing values
    # -------------------------------------------------

    missing_report = {}

    for column in df.columns:

        count = int(df[column].isna().sum())

        if count > 0:
            missing_report[column] = {
                "missing_values": count,
                "missing_percentage": round(
                    count / len(df) * 100, 2
                ) if len(df) else 0,
            }

    report["checks"]["missing_values"] = missing_report

    # -------------------------------------------------
    # CHECK 9: Training-label status
    # -------------------------------------------------

    label_col = find_column(
        df,
        ["training_label_status"]
    )

    if label_col:

        report["checks"]["training_labels"] = {
            "status_counts": (
                df[label_col]
                .value_counts(dropna=False)
                .to_dict()
            ),
            "validated_labels_available": False,
        }

    else:

        report["checks"]["training_labels"] = {
            "validated_labels_available": False,
            "note": "No training-label column found.",
        }

    # -------------------------------------------------
    # Save pair coverage table
    # -------------------------------------------------

    coverage_rows = []

    for cancer in CANCERS:

        coverage_rows.append({
            "cancer": cancer,
            "unique_pairs": len(pair_sets.get(cancer, set())),
            "expected_pairs": EXPECTED_PAIRS,
            "passed": (
                len(pair_sets.get(cancer, set()))
                == EXPECTED_PAIRS
            ),
        })

    pd.DataFrame(coverage_rows).to_csv(
        OUTPUT / "pair_coverage_report.csv",
        index=False
    )

    # -------------------------------------------------
    # Final report
    # -------------------------------------------------

    report["overall_structural_pass"] = all([
        len(genes) == EXPECTED_GENES,
        all(
            len(pair_sets[c]) == EXPECTED_PAIRS
            for c in CANCERS
        ),
        len(self_pairs) == 0,
    ])

    report_path = OUTPUT / "biological_evidence_qc_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\nSTAGE 4B QUALITY CONTROL FINISHED")

    print(f"Total rows: {len(df)}")
    print(f"Candidate genes: {len(genes)}")

    for cancer in CANCERS:
        print(
            f"{cancer.title()}: "
            f"{len(pair_sets[cancer])} unique pairs"
        )

    print(
        "Structural checks:",
        "PASSED" if report["overall_structural_pass"]
        else "REQUIRES REVIEW"
    )

    print(f"Output folder: {OUTPUT}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()