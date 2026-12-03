"""
BiSpec Pairwise AI: expression-matrix provenance check.

This is an inspection-only script. It reads the existing preprocessing JSON reports
and checks their recorded evidence for X/raw.X statistics, metadata, and provenance
notes. It does not open the large .h5ad datasets, filter cells/genes, normalize data,
or modify any existing files.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "results" / "preprocessing"
OUTPUT_PATH = REPORT_DIR / "matrix_provenance_review.json"

REPORTS = {
    "Breast cancer": REPORT_DIR / "breast_cancer_complete_preprocessing_report.json",
    "Liver cancer": REPORT_DIR / "liver_cancer_complete_preprocessing_report.json",
    "Colorectal cancer": REPORT_DIR / "colorectal_cancer_complete_preprocessing_report.json",
}

KEYWORDS = (
    "source", "study", "accession", "normaliz", "log1p", "raw count",
    "raw_count", "provenance", "expression", "matrix", "transform",
    "integer", "negative", "sparse", "nonzero", "gene_id", "gene_ids",
    "layer", "count",
)

def walk(obj, path="$"):
    """Yield (path, value) for every nested JSON value."""
    yield path, obj
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from walk(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from walk(value, f"{path}[{index}]")

def load_report(label, path):
    if not path.exists():
        return {"dataset": label, "error": f"Missing report: {path}"}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"dataset": label, "error": f"Could not read JSON: {exc}"}

    evidence = []
    for item_path, value in walk(report):
        if not isinstance(value, (dict, list)):
            path_text = item_path.lower()
            if any(word in path_text for word in KEYWORDS):
                text = str(value)
                if len(text) > 500:
                    text = text[:500] + "... [truncated]"
                evidence.append({"path": item_path, "value": text})

    return {
        "dataset": label,
        "report_path": str(path),
        "top_level_keys": list(report.keys()) if isinstance(report, dict) else [],
        "evidence": evidence,
        "provenance_conclusion": (
            "Not established from inspection statistics alone. Source-study "
            "documentation and processing methods must be checked before choosing "
            "the matrix for normalization."
        ),
    }

def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = [load_report(label, path) for label, path in REPORTS.items()]
    output = {
        "purpose": "Inspection-only review of existing reports for matrix provenance evidence",
        "limitations": [
            "This script reads existing JSON reports only; it does not open .h5ad datasets.",
            "Numerical patterns such as integer-like or negative values do not prove provenance.",
            "The meaning of AnnData raw.X is dataset-specific and must be verified from source documentation.",
            "No filtering, normalization, or modification of source datasets was performed."
        ],
        "datasets": results,
        "recommended_next_step": (
            "Use the dataset source/accession and original study methods to establish whether "
            "X and raw.X are counts, normalized values, or transformed values. If the reports "
            "do not record source accession or matrix provenance, inspect the AnnData uns/var/obs "
            "metadata read-only in a separate small script, then verify against the original study."
        ),
    }
    OUTPUT_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 70)
    print("MATRIX PROVENANCE EVIDENCE REVIEW")
    print("=" * 70)
    for item in results:
        print(f"\n{item['dataset']}")
        if "error" in item:
            print(f"  ERROR: {item['error']}")
            continue
        print(f"  Existing report found: {item['report_path']}")
        print(f"  Top-level sections: {', '.join(item['top_level_keys']) or '(none)'}")
        print(f"  Matching evidence entries: {len(item['evidence'])}")
        if item["evidence"]:
            for entry in item["evidence"][:12]:
                print(f"  - {entry['path']}: {entry['value']}")
            if len(item["evidence"]) > 12:
                print(f"  ... and {len(item['evidence']) - 12} more entries in JSON")
        print("  Conclusion: matrix provenance is NOT confirmed by this report review.")

    print(f"\nReview JSON:\n{OUTPUT_PATH}")
    print("\nNo original .h5ad datasets were opened or modified.")
    print("No filtering or normalization was performed.")

if __name__ == "__main__":
    main()
