from pathlib import Path
import anndata as ad
import json

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver": ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad",
    "Breast": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}

OUTPUT = ROOT / "results/gene_metadata"
OUTPUT.mkdir(parents=True, exist_ok=True)

results = {}

for name, path in DATASETS.items():
    data = ad.read_h5ad(path, backed="r")

    print(f"\n{'=' * 50}\n{name}")

    annotation = {}

    for column in data.var.columns:
        values = data.var[column].dropna().astype(str).unique()[:12]
        annotation[column] = values.tolist()
        print(f"{column}: {values.tolist()}")

    results[name] = annotation
    data.file.close()

report = OUTPUT / "gene_annotation_examples.json"
report.write_text(json.dumps(results, indent=4), encoding="utf-8")

print("\nReport saved:", report)
