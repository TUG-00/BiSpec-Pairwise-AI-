import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = BASE_DIR / "results"

report_files = [
    "gse164690_inspection.json",
    "gse205013_inspection.json",
    "tar_matrix_inspection.json",
    "hcc_expression_inspection.json",
    "hcc_values_inspection.json",
    "hcc_raw_inspection.json",
    "hcc_preprocessing_summary.json",
    "lung_structure_inspection.json",
]

summary = {}

for filename in report_files:
    path = RESULTS_DIR / filename

    if not path.exists():
        summary[filename] = {"status": "Report not found"}
        continue

    try:
        with path.open("r", encoding="utf-8") as file:
            summary[filename] = json.load(file)
    except Exception as error:
        summary[filename] = {
            "status": "Could not read report",
            "error": str(error),
        }

output_path = RESULTS_DIR / "final_inspection_summary.json"

with output_path.open("w", encoding="utf-8") as file:
    json.dump(summary, file, indent=2, default=str)

print("=" * 60)
print("FINAL DATASET INSPECTION SUMMARY")
print("=" * 60)

for filename, report in summary.items():
    print(f"\n{filename}")
    print("-" * 40)

    if isinstance(report, dict):
        for key, value in report.items():
            if isinstance(value, (dict, list)):
                print(f"{key}: [details saved in JSON]")
            else:
                print(f"{key}: {value}")

print(f"\nConsolidated report saved to:\n{output_path}")