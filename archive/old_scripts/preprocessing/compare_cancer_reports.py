from pathlib import Path
import json
import csv


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "results" / "preprocessing"

REPORT_FILES = {
    "breast": REPORT_DIR / "breast_cancer_complete_preprocessing_report.json",
    "liver": REPORT_DIR / "liver_cancer_complete_preprocessing_report.json",
    "colorectal": REPORT_DIR / "colorectal_cancer_complete_preprocessing_report.json",
}

JSON_OUTPUT = REPORT_DIR / "cancer_dataset_comparison.json"
CSV_OUTPUT = REPORT_DIR / "cancer_dataset_comparison.csv"


# ============================================================
# HELPERS
# ============================================================

def read_report(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found:\n{path}\n"
            "Run the corresponding *_all.py program first."
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def matrix_summary(report, matrix_name):
    matrices = report.get("matrix_verification", {})
    stats = matrices.get(matrix_name)

    if not isinstance(stats, dict):
        return {
            "shape": None,
            "sample_shape": None,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "negative_values": None,
            "zero_fraction": None,
            "nonzero_fraction": None,
            "integer_like_fraction": None,
            "finite_values": None,
            "non_finite_values": None,
        }

    return {
        "shape": stats.get("shape"),
        "sample_shape": stats.get("sample_shape"),
        "minimum": stats.get("minimum"),
        "maximum": stats.get("maximum"),
        "mean": stats.get("mean"),
        "negative_values": stats.get("negative_values"),
        "zero_fraction": stats.get("zero_fraction"),
        "nonzero_fraction": stats.get("nonzero_fraction"),
        "integer_like_fraction": stats.get("integer_like_fraction"),
        "finite_values": stats.get("finite_values"),
        "non_finite_values": stats.get("non_finite_values"),
    }


def get_dataset_summary(name, report):
    validation = report.get("dataset_validation", {})
    identifiers = report.get("gene_identifier_inspection", {})
    qc = report.get("cell_quality_control", {})
    readiness = report.get("normalization_readiness", {})

    return {
        "dataset": name,
        "cells": validation.get("cells"),
        "features_in_X": validation.get("features_in_X"),
        "features_in_raw_X": validation.get("features_in_raw_X"),
        "raw_available": validation.get("raw_available"),
        "gene_names_unique": validation.get("gene_names_unique"),
        "duplicate_gene_identifiers": identifiers.get("duplicate_identifiers"),
        "empty_gene_identifiers": identifiers.get("empty_identifiers"),
        "potential_qc_columns": qc.get("available_qc_columns", []),
        "normalization_performed": readiness.get(
            "normalization_performed", False
        ),
        "filtering_performed": readiness.get("filtering_performed", False),
        "X": matrix_summary(report, "X"),
        "raw.X": matrix_summary(report, "raw.X"),
        "stages_completed": report.get("stages_completed", []),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("CANCER DATASET REPORT COMPARISON")
    print("=" * 70)

    reports = {
        name: read_report(path)
        for name, path in REPORT_FILES.items()
    }

    summaries = [
        get_dataset_summary(name, report)
        for name, report in reports.items()
    ]

    comparison = {
        "project": "BiSpec Pairwise AI",
        "purpose": (
            "Compare existing inspection reports. No .h5ad datasets are "
            "opened or modified by this program."
        ),
        "datasets": summaries,
        "interpretation_notes": [
            (
                "Matrix statistics are based on representative samples, "
                "not a full scan of every expression value."
            ),
            (
                "Integer-like values do not prove that a matrix contains "
                "original raw counts."
            ),
            (
                "The presence of raw.X does not prove that it contains "
                "unprocessed raw counts."
            ),
            (
                "No filtering or normalization was performed in the "
                "underlying inspection programs."
            ),
        ],
        "next_steps": [
            "Review the source publication and dataset processing history.",
            "Establish the provenance and scale of X and raw.X.",
            "Choose QC and normalization methods based on that evidence.",
        ],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(JSON_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=4, ensure_ascii=False)

    # Create a concise CSV for easy viewing in Excel.
    csv_rows = []

    for item in summaries:
        row = {
            "dataset": item["dataset"],
            "cells": item["cells"],
            "features_in_X": item["features_in_X"],
            "features_in_raw_X": item["features_in_raw_X"],
            "raw_available": item["raw_available"],
            "duplicate_gene_identifiers": item[
                "duplicate_gene_identifiers"
            ],
            "empty_gene_identifiers": item["empty_gene_identifiers"],
            "potential_qc_columns": "; ".join(
                item["potential_qc_columns"]
            ),
        }

        for matrix_name in ("X", "raw.X"):
            stats = item[matrix_name]
            prefix = matrix_name.replace(".", "_")

            for key in (
                "minimum",
                "maximum",
                "mean",
                "negative_values",
                "zero_fraction",
                "nonzero_fraction",
                "integer_like_fraction",
                "finite_values",
                "non_finite_values",
            ):
                row[f"{prefix}_{key}"] = stats.get(key)

        csv_rows.append(row)

    fieldnames = list(csv_rows[0].keys()) if csv_rows else []

    with open(
        CSV_OUTPUT,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\nComparison completed.")
    print("\nDataset overview:")

    for item in summaries:
        print(f"\n{item['dataset'].title()} cancer")
        print(f"  Cells: {item['cells']}")
        print(f"  Features in X: {item['features_in_X']}")
        print(f"  Features in raw.X: {item['features_in_raw_X']}")
        print(
            "  Duplicate gene identifiers:",
            item["duplicate_gene_identifiers"]
        )
        print(
            "  Potential QC columns:",
            ", ".join(item["potential_qc_columns"])
        )

    print("\nJSON report:")
    print(JSON_OUTPUT)

    print("\nCSV report:")
    print(CSV_OUTPUT)

    print(
        "\nNo original datasets were opened or modified. "
        "No filtering or normalization was performed."
    )


if __name__ == "__main__":
    main()
