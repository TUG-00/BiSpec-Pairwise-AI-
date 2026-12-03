import json
from pathlib import Path

import anndata as ad


ROOT = Path(__file__).resolve().parents[2]

DATASETS = {
    "breast_cancer": ROOT / "data" / "raw" / "breast_cancer.h5ad",
    "liver_cancer": ROOT / "data" / "raw" / "GSE156625_HCCscanpyobj.h5ad",
    "colorectal_cancer": ROOT / "data" / "raw" / "colorectal_cancer.h5ad",
}

OUTPUT_DIR = ROOT / "results" / "inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def describe_value(value, depth=0, max_depth=3):
    """Summarize metadata without printing large arrays or matrices."""

    if depth > max_depth:
        return f"<maximum depth {max_depth} reached>"

    if value is None:
        return None

    if isinstance(value, dict):
        result = {}

        for key, item in list(value.items())[:40]:
            result[str(key)] = describe_value(
                item,
                depth + 1,
                max_depth,
            )

        if len(value) > 40:
            result["_remaining_keys"] = len(value) - 40

        return result

    if isinstance(value, (list, tuple)):
        return {
            "type": type(value).__name__,
            "length": len(value),
            "sample": [
                describe_value(item, depth + 1, max_depth)
                for item in value[:10]
            ],
        }

    if hasattr(value, "shape"):
        return {
            "type": type(value).__name__,
            "shape": list(value.shape),
            "dtype": str(getattr(value, "dtype", "unknown")),
        }

    if hasattr(value, "dtype") and hasattr(value, "name"):
        return {
            "type": type(value).__name__,
            "dtype": str(value.dtype),
        }

    if isinstance(value, (str, int, float, bool)):
        text = str(value)

        if len(text) > 500:
            text = text[:500] + "... [truncated]"

        return value

    return str(type(value).__name__)


def inspect_dataset(name, file_path):
    print("\n" + "=" * 70)
    print(f"DATASET: {name}")
    print("=" * 70)

    if not file_path.exists():
        print(f"ERROR: Dataset not found: {file_path}")

        return {
            "dataset": name,
            "error": f"Dataset not found: {file_path}",
        }

    result = {
        "dataset": name,
        "file": str(file_path),
        "inspection_mode": "backed read-only",
    }

    try:
        data = ad.read_h5ad(file_path, backed="r")

        try:
            result["shape"] = list(data.shape)
            result["X_shape"] = list(data.X.shape)
            result["X_dtype"] = str(getattr(data.X, "dtype", "unknown"))

            print(f"File: {file_path}")
            print(f"Shape: {data.shape}")
            print(f"X dtype: {result['X_dtype']}")

            # Inspect layers without loading their full contents.
            result["layers"] = {}

            for layer_name in data.layers.keys():
                layer = data.layers[layer_name]

                result["layers"][layer_name] = {
                    "shape": list(layer.shape),
                    "dtype": str(getattr(layer, "dtype", "unknown")),
                }

            print(f"Layers: {list(data.layers.keys())}")

            # Inspect variable and observation metadata column names.
            result["obs_columns"] = [str(x) for x in data.obs.columns]
            result["var_columns"] = [str(x) for x in data.var.columns]

            print(f"Observation metadata columns: {result['obs_columns']}")
            print(f"Gene metadata columns: {result['var_columns']}")

            # Record a limited number of metadata values.
            result["uns_metadata"] = describe_value(
                dict(data.uns),
                max_depth=3,
            )

            print(f"Unstructured metadata keys: {list(data.uns.keys())}")

            # Inspect raw metadata when available.
            if data.raw is not None:
                result["raw_available"] = True
                result["raw_shape"] = list(data.raw.shape)
                result["raw_var_columns"] = [
                    str(x) for x in data.raw.var.columns
                ]

                print(f"raw.X shape: {data.raw.shape}")
                print(
                    "raw gene metadata columns: "
                    f"{result['raw_var_columns']}"
                )
            else:
                result["raw_available"] = False
                print("raw.X: not available")

            # Collect likely source-study or processing annotations.
            searchable = json.dumps(
                result.get("uns_metadata", {}),
                ensure_ascii=False,
            ).lower()

            terms = [
                "geo",
                "gse",
                "accession",
                "normaliz",
                "log1p",
                "raw count",
                "raw_count",
                "scanpy",
                "scrna",
                "single cell",
                "study",
                "author",
                "source",
                "processing",
            ]

            result["metadata_search_terms"] = {
                term: term in searchable
                for term in terms
            }

            print("\nPotential study/processing keywords:")
            for term, found in result["metadata_search_terms"].items():
                if found:
                    print(f"  Found: {term}")

        finally:
            data.file.close()

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"ERROR: {result['error']}")

    return result


def main():
    results = []

    for name, file_path in DATASETS.items():
        results.append(inspect_dataset(name, file_path))

    output_file = OUTPUT_DIR / "dataset_metadata_inspection.json"

    output_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("METADATA INSPECTION COMPLETED")
    print("=" * 70)
    print(f"Report saved to:\n{output_file}")
    print("\nNo filtering or normalization was performed.")
    print("The datasets were opened in backed read-only mode.")


if __name__ == "__main__":
    main()