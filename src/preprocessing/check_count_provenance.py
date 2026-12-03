from pathlib import Path
import anndata as ad
import json

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver": ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad",
    "Breast": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}

results = {}

for name, path in DATASETS.items():
    print(f"\n{'=' * 45}\n{name}")

    data = ad.read_h5ad(path, backed="r")

    results[name] = {
        "uns_keys": list(data.uns.keys()),
        "obs_columns": list(data.obs.columns),
        "var_columns": list(data.var.columns),
        "layers": list(data.layers.keys()),
        "raw_available": data.raw is not None,
        "raw_shape": (
            list(data.raw.shape) if data.raw is not None else None
        )
    }

    print("Metadata keys:", results[name]["uns_keys"])
    print("Cell metadata:", results[name]["obs_columns"])
    print("Gene metadata:", results[name]["var_columns"])
    print("Layers:", results[name]["layers"])

    data.file.close()

output = ROOT / "results/characterization/count_provenance.json"
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(results, indent=4), encoding="utf-8")

print("\nSaved:", output)
