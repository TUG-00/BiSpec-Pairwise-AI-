from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "results/gene_metadata/combined_gene_mapping.csv"
OUTPUT = ROOT / "results/gene_metadata"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

gene_sets = {
    name: set(
        group.loc[
            group["gene_symbol"].notna()
            & (group["gene_symbol"].str.strip() != ""),
            "gene_symbol"
        ].str.upper()
    )
    for name, group in df.groupby("dataset")
}

liver = gene_sets["Liver"]
breast = gene_sets["Breast"]
colorectal = gene_sets["Colorectal"]

common_all = liver & breast & colorectal
liver_breast = liver & breast
liver_colorectal = liver & colorectal
breast_colorectal = breast & colorectal

results = {
    "Liver_unique": sorted(liver - breast - colorectal),
    "Breast_unique": sorted(breast - liver - colorectal),
    "Colorectal_unique": sorted(colorectal - liver - breast),
    "Common_all_three": sorted(common_all),
    "Liver_Breast": sorted(liver_breast),
    "Liver_Colorectal": sorted(liver_colorectal),
    "Breast_Colorectal": sorted(breast_colorectal)
}

for name, genes in results.items():
    pd.DataFrame({"gene_symbol": genes}).to_csv(
        OUTPUT / f"{name.lower()}_genes.csv",
        index=False
    )
    print(f"{name}: {len(genes)}")

print("\nCOMMON GENE ANALYSIS COMPLETED")
print("Results:", OUTPUT)
