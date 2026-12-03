from pathlib import Path
import anndata as ad
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "Liver": ROOT / "data/raw/GSE156625_HCCscanpyobj.h5ad",
    "Breast": ROOT / "backup_supplementary/breast_cancer.h5ad",
    "Colorectal": ROOT / "backup_supplementary/colorectal_cancer.h5ad"
}

OUTPUT = ROOT / "results/gene_metadata"
OUTPUT.mkdir(parents=True, exist_ok=True)

all_genes = []

for name, path in DATASETS.items():
    print(f"\nProcessing {name}...")

    data = ad.read_h5ad(path, backed="r")
    var = data.var

    if name == "Liver":
        symbols = data.var_names.astype(str)
        ids = (
            var["gene_ids"].astype(str)
            if "gene_ids" in var
            else pd.Series([""] * len(symbols), index=var.index)
        )
        mito = symbols.str.upper().str.startswith(
            ("MT-", "MT.", "MT_")
        )

    elif name == "Breast":
        symbols = var["feature_name"].astype(str)
        ids = data.var_names.astype(str)
        mito = (
            var["mt"].fillna(False).astype(bool)
            if "mt" in var
            else symbols.str.upper().str.startswith("MT-")
        )

    else:
        symbols = var["gene"].astype(str)
        ids = data.var_names.astype(str)
        mito = symbols.str.upper().str.startswith("MT-")

    table = pd.DataFrame({
        "dataset": name,
        "gene_id": list(ids),
        "gene_symbol": list(symbols),
        "is_mitochondrial": list(mito)
    })

    table["gene_symbol"] = table["gene_symbol"].str.strip()
    table["gene_symbol"] = table["gene_symbol"].replace(
        {"nan": "", "": ""}
    )

    all_genes.append(table)
    print("Genes:", len(table))
    print("Mitochondrial:", int(table["is_mitochondrial"].sum()))

    data.file.close()

combined = pd.concat(all_genes, ignore_index=True)

combined.to_csv(
    OUTPUT / "combined_gene_mapping.csv",
    index=False
)

print("\nGENE MAPPING COMPLETED")
print("Total records:", len(combined))
print("Unique gene symbols:",
      combined.loc[
          combined["gene_symbol"] != "", "gene_symbol"
      ].nunique())
print("Saved:", OUTPUT / "combined_gene_mapping.csv")
