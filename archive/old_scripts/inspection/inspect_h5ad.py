from pathlib import Path
import gzip
import shutil

import anndata as ad


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"

COMPRESSED_FILE = RAW_DIR / "GSE156625_HCCscanpyobj.h5ad.gz"
TEMP_FILE = RAW_DIR / "GSE156625_HCCscanpyobj.h5ad"


def main():
    if not COMPRESSED_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {COMPRESSED_FILE}"
        )

    # Decompress only if the output does not already exist.
    # This avoids repeating a potentially lengthy operation.
    if not TEMP_FILE.exists():
        print("Decompressing H5AD file...")
        print("This may take several minutes.")

        with gzip.open(COMPRESSED_FILE, "rb") as source:
            with TEMP_FILE.open("wb") as destination:
                shutil.copyfileobj(
                    source,
                    destination,
                    length=8 * 1024 * 1024,
                )

        print("Decompression completed.")
    else:
        print("Using the existing decompressed H5AD file.")

    print("\nReading AnnData metadata...")

    # Backed mode avoids loading the complete expression matrix
    # into RAM immediately.
    adata = ad.read_h5ad(TEMP_FILE, backed="r")

    print("\n========== DATASET SUMMARY ==========")
    print("Number of cells:", adata.n_obs)
    print("Number of genes/features:", adata.n_vars)
    print("Matrix shape:", adata.shape)

    print("\nObservation metadata columns:")
    print(list(adata.obs.columns))

    print("\nVariable metadata columns:")
    print(list(adata.var.columns))

    print("\nObservation metadata preview:")
    print(adata.obs.head())

    print("\nVariable metadata preview:")
    print(adata.var.head())

    print("\n========== INSPECTION COMPLETE ==========")

    adata.file.close()


if __name__ == "__main__":
    main()