from pathlib import Path
import json
import numpy as np
import scipy.sparse as sp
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
    / "hcc_raw_inspection.json"
)


def main():
    print("=" * 55)
    print("HCC RAW EXPRESSION OBJECT INSPECTION")
    print("=" * 55)

    adata = sc.read_h5ad(DATA_FILE, backed="r")

    try:
        if adata.raw is None:
            print("No raw expression object is available.")
            return

        raw = adata.raw

        print("Raw matrix shape:", raw.shape)
        print("Raw genes/features:", raw.n_vars)

        gene_names = raw.var_names[:15].tolist()

        print("\nFirst 15 raw gene names:")
        for gene in gene_names:
            print(gene)

        # Read only a small slice of the raw matrix.
        sample = raw.X[:20, :20]

        # Convert only this small slice if it is sparse.
        if sp.issparse(sample):
            sample = sample.toarray()
        else:
            sample = np.asarray(sample)

        print("\nRaw expression sample shape:", sample.shape)
        print("Minimum:", float(np.min(sample)))
        print("Maximum:", float(np.max(sample)))
        print("Mean:", float(np.mean(sample)))
        print(
            "Integer-like values:",
            bool(np.allclose(sample, np.round(sample))),
        )

        report = {
            "dataset": "GSE156625",
            "raw_shape": list(raw.shape),
            "raw_gene_count": int(raw.n_vars),
            "raw_gene_examples": gene_names,
            "sample_shape": list(sample.shape),
            "minimum": float(np.min(sample)),
            "maximum": float(np.max(sample)),
            "mean": float(np.mean(sample)),
            "integer_like_values": bool(
                np.allclose(sample, np.round(sample))
            ),
        }

        REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

        REPORT_FILE.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("\nReport saved to:", REPORT_FILE)

    finally:
        adata.file.close()


if __name__ == "__main__":
    main()