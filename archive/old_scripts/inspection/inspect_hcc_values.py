from pathlib import Path
import json
import numpy as np
import scanpy as sc

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "GSE156625_HCCscanpyobj.h5ad"
)

REPORT_FILE = (
    PROJECT_DIR
    / "results"
    / "hcc_values_inspection.json"
)


def main():
    print("=" * 55)
    print("HCC EXPRESSION VALUE INSPECTION")
    print("=" * 55)

    adata = sc.read_h5ad(DATA_FILE, backed="r")

    # Read only a small slice of the main matrix.
    sample = np.asarray(adata.X[:20, :20])

    print("Sample shape:", sample.shape)
    print("Minimum:", float(np.nanmin(sample)))
    print("Maximum:", float(np.nanmax(sample)))
    print("Mean:", float(np.nanmean(sample)))
    print("All finite:", bool(np.isfinite(sample).all()))
    print("Integer-like values:", bool(
        np.allclose(sample, np.round(sample))
    ))

    report = {
        "dataset": "GSE156625",
        "sample_shape": list(sample.shape),
        "minimum": float(np.nanmin(sample)),
        "maximum": float(np.nanmax(sample)),
        "mean": float(np.nanmean(sample)),
        "all_finite": bool(np.isfinite(sample).all()),
        "integer_like_values": bool(
            np.allclose(sample, np.round(sample))
        ),
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    adata.file.close()

    print("\nReport saved to:", REPORT_FILE)


if __name__ == "__main__":
    main()