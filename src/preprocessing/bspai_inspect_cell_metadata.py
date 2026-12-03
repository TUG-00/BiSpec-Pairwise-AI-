from pathlib import Path
import json
import pandas as pd
import anndata as ad

ROOT = Path(__file__).resolve().parents[2]

INPUTS = {
    "Liver": ROOT / "data/processed/harmonized/liver_common_genes.h5ad",
    "Breast": ROOT / "data/processed/harmonized/breast_common_genes.h5ad",
    "Colorectal": ROOT / "data/processed/harmonized/colorectal_common_genes.h5ad",
}

OUT = ROOT / "results/metadata_inspection"
OUT.mkdir(parents=True, exist_ok=True)


def inspect_dataset(name, path):
    print("\n" + "=" * 70)
    print(f"{name}: {path}")

    if not path.exists():
        print("DATASET NOT FOUND")
        return {"status": "MISSING_FILE"}

    adata = None

    try:
        print("Reading metadata...")
        adata = ad.read_h5ad(path, backed="r")

        obs = adata.obs

        result = {
            "status": "INSPECTED",
            "path": str(path),
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "uns_keys": list(adata.uns.keys()),
            "obs_columns": {}
        }

        print(f"Cells: {adata.n_obs:,}")
        print(f"Genes: {adata.n_vars:,}")

        for column in obs.columns:
            series = obs[column]
            unique_count = int(series.nunique(dropna=True))

            details = {
                "dtype": str(series.dtype),
                "unique_count": unique_count,
                "missing_count": int(series.isna().sum())
            }

            if unique_count <= 30:
                counts = series.astype("string").fillna("<NA>").value_counts()
                details["top_values"] = [
                    {"value": str(k), "count": int(v)}
                    for k, v in counts.head(20).items()
                ]

            result["obs_columns"][str(column)] = details

            print(
                f"\nColumn: {column} | "
                f"Unique: {unique_count} | "
                f"Missing: {details['missing_count']}"
            )

            for item in details.get("top_values", [])[:10]:
                print(f"  {item['value']}: {item['count']}")

        return result

    except Exception as error:
        print(f"ERROR: {error}")
        return {"status": "ERROR", "error": str(error)}

    finally:
        if adata is not None:
            adata.file.close()


def main():
    report = {
        "status": "COMPLETED",
        "datasets": {}
    }

    csv_rows = []

    for name, path in INPUTS.items():
        result = inspect_dataset(name, path)
        report["datasets"][name] = result

        for column, details in result.get("obs_columns", {}).items():
            csv_rows.append({
                "dataset": name,
                "column": column,
                "dtype": details["dtype"],
                "unique_count": details["unique_count"],
                "missing_count": details["missing_count"],
                "top_values": json.dumps(
                    details.get("top_values", []),
                    ensure_ascii=False
                )
            })

    json_path = OUT / "cell_metadata_inspection.json"
    csv_path = OUT / "cell_metadata_columns.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    print("\nMETADATA INSPECTION FINISHED")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print("Original datasets were not modified.")


if __name__ == "__main__":
    main()
