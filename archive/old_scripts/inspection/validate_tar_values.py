from pathlib import Path
import tarfile
import gzip
import io
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

DATASETS = {
    "GSE164690": RAW / "GSE164690_RAW.tar",
    "GSE205013": RAW / "GSE205013_RAW.tar",
}


def open_member(archive, member):
    stream = archive.extractfile(member)
    if stream is None:
        raise RuntimeError(f"Cannot read {member.name}")

    data = stream.read()

    # Handle gzip-compressed members, if present.
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)

    return io.BytesIO(data)


def inspect_dataset(name, archive_path):
    print(f"\n{'=' * 55}\n{name}\n{'=' * 55}")

    report = {"dataset": name, "samples_checked": []}

    with tarfile.open(archive_path, "r:*") as archive:
        members = archive.getmembers()

        matrices = [
            m for m in members
            if m.isfile() and "matrix.mtx" in Path(m.name).name.lower()
        ]

        for member in matrices[:2]:
            with open_member(archive, member) as stream:
                header = stream.readline().decode(
                    "utf-8", errors="replace"
                ).strip()

                line = stream.readline().decode(
                    "utf-8", errors="replace"
                ).strip()

                while line.startswith("%"):
                    line = stream.readline().decode(
                        "utf-8", errors="replace"
                    ).strip()

                dimensions = [int(x) for x in line.split()]
                if len(dimensions) != 3:
                    raise ValueError(
                        f"Unexpected MatrixMarket dimensions: {line}"
                    )

                rows, columns, expected_nnz = dimensions

                values = []
                invalid_lines = 0

                # Sample up to 100,000 nonzero entries.
                for _ in range(min(expected_nnz, 100_000)):
                    raw_line = stream.readline()
                    if not raw_line:
                        break

                    try:
                        values.append(float(raw_line.split()[-1]))
                    except (ValueError, IndexError):
                        invalid_lines += 1

                arr = np.asarray(values, dtype=np.float64)

                sample_report = {
                    "matrix_file": member.name,
                    "header": header,
                    "rows_genes": rows,
                    "columns_cells": columns,
                    "declared_nonzero_entries": expected_nnz,
                    "values_examined": int(arr.size),
                    "invalid_lines": invalid_lines,
                    "all_finite": bool(np.isfinite(arr).all()),
                    "minimum_sampled_value": (
                        float(arr.min()) if arr.size else None
                    ),
                    "maximum_sampled_value": (
                        float(arr.max()) if arr.size else None
                    ),
                    "integer_like_sampled_values": (
                        bool(np.allclose(arr, np.round(arr)))
                        if arr.size else None
                    ),
                }

                report["samples_checked"].append(sample_report)

                print(json.dumps(sample_report, indent=2))

    return report


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    combined = {}

    for name, path in DATASETS.items():
        combined[name] = inspect_dataset(name, path)

    output = RESULTS / "tar_value_validation.json"
    output.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print(f"\nValidation report saved to: {output}")


if __name__ == "__main__":
    main()
    