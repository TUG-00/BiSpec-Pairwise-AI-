from pathlib import Path
import json
import pandas as pd
import anndata as ad

# Project root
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
        print("ERROR: Dataset file not found.")
        return {"status": "MISSING_FILE", "path": str(path)}

    adata = None

    try:
        print("Reading metadata...")
        adata = ad.read_h5ad(path, backed="r")

        obs = adata.obs

        print(f"Cells: {adata.n_obs:,}")
        print(f"Genes: {adata.n_vars:,}")
        print(f"Metadata columns: {list(obs.columns)}")
        print(f"Unstructured metadata keys: {list(adata.uns.keys())}")

        dataset_report = {
            "status": "INSPECTED",
            "path": str(path),
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "uns_keys": [str(k) for k in adata.uns.keys()],
            "obs_columns": {}
        }

        for column in obs.columns:
            series = obs[column]

            unique_count = int(series.nunique(dropna=True))
            missing_count = int(series.isna().sum())

            details = {
                "dtype": str(series.dtype),
                "unique_count": unique_count,
                "missing_count": missing_count
            }

            if unique_count <= 30:
                counts = (
                    series.astype("string")
                    .fillna("<NA>")
                    .value_counts()
                )

                details["top_values"] = [
                    {"value": str(value), "count": int(count)}
                    for value, count in counts.head(20).items()
                ]

            dataset_report["obs_columns"][str(column)] = details

            print(
                f"\nColumn: {column} | "
                f"Unique: {unique_count} | "
                f"Missing: {missing_count}"
            )

            if "top_values" in details:
                for item in details["top_values"][:10]:
                    print(
                        f"  {item['value']}: "
                        f"{item['count']}"
                    )

        return dataset_report

    except Exception as error:
        print(f"ERROR inspecting {name}: {error}")
        return {
            "status": "ERROR",
            "path": str(path),
            "error": str(error)
        }

    finally:
        if adata is not None:
            adata.file.close()


def main():
    report = {
        "status": "COMPLETED",
        "purpose": (
            "Inspect cell annotations to identify cell types "
            "and tumor/normal labels before biological "
            "feature engineering."
        ),
        "datasets": {}
    }

    csv_rows = []

    for name, path in INPUTS.items():
        result = inspect_dataset(name, path)
        report["datasets"][name] = result

        for column, details in result.get(
            "obs_columns", {}
        ).items():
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

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    print("\n" + "=" * 70)
    print("METADATA INSPECTION FINISHED")
    print(f"JSON report: {json_path}")
    print(f"CSV summary: {csv_path}")
    print("Original datasets were not modified.")


if __name__ == "__main__":
    main()
