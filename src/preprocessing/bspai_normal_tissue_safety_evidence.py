from pathlib import Path
import json
import zipfile
import io
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FEATURE_FILE = ROOT / "results" / "biological_features" / "candidate_targets" / "liver_candidate_target_summary.csv"
OUT = ROOT / "results" / "biological_evidence" / "normal_tissue_safety"
CACHE = ROOT / "data" / "external" / "human_protein_atlas_v26"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

HPA_BASE = "https://www.proteinatlas.org/download/tsv/"
FILES = {
    "gtex_rna": "rna_tissue_gtex.tsv.zip",
    "normal_ihc": "normal_ihc_data.tsv.zip",
}
SOURCE_URLS = {
    "gtex_rna": HPA_BASE + FILES["gtex_rna"],
    "normal_ihc": HPA_BASE + FILES["normal_ihc"],
}
HPA_VERSION = "26.0"
ENSEMBL_VERSION = "109"

def download_zip(key, filename):
    local = CACHE / filename
    if not local.exists() or local.stat().st_size == 0:
        url = SOURCE_URLS[key]
        print(f"Downloading {filename} ...")
        response = requests.get(url, timeout=180, headers={"User-Agent": "BSPAI-research/1.0"})
        response.raise_for_status()
        if not response.content[:2] == b"PK":
            raise RuntimeError(
                f"Expected a ZIP file from {url}, but received unexpected content. "
                "Check the Human Protein Atlas download page."
            )
        local.write_bytes(response.content)
    return local

def read_tsv_from_zip(path):
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith((".tsv", ".txt"))]
        if not names:
            raise RuntimeError(f"No TSV file found inside {path.name}")
        with zf.open(names[0]) as handle:
            return pd.read_csv(handle, sep="\t", low_memory=False)

def load_measured_genes():
    # Candidate expression outputs are the authoritative measured-gene list.
    candidates = [
        ROOT / "results/biological_features/candidate_targets/liver_candidate_target_expression.csv",
        ROOT / "results/biological_features/candidate_targets/breast_candidate_target_expression.csv",
        ROOT / "results/biological_features/candidate_targets/colorectal_candidate_target_expression.csv",
    ]
    gene_sets = []
    for path in candidates:
        if not path.exists():
            raise FileNotFoundError(f"Required measured-gene file not found: {path}")
        df = pd.read_csv(path, usecols=["gene"])
        gene_sets.append(set(df["gene"].astype(str).str.upper().unique()))
    genes = sorted(set.intersection(*gene_sets))
    if not genes:
        raise RuntimeError("No common measured candidate genes found across all three cancers.")
    return genes

def find_col(df, candidates):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise ValueError(f"Could not find any of {candidates} in columns: {list(df.columns)}")

def main():
    genes = load_measured_genes()
    print(f"Measured candidate genes found across all cancers: {len(genes)}")

    gtex_path = download_zip("gtex_rna", FILES["gtex_rna"])
    ihc_path = download_zip("normal_ihc", FILES["normal_ihc"])

    gtex = read_tsv_from_zip(gtex_path)
    ihc = read_tsv_from_zip(ihc_path)

    # HPA v26.0 gene-level GTEx tissue data (GTEx v10).
    g_gene = find_col(gtex, ["Gene name", "Gene Name"])
    g_tissue = find_col(gtex, ["Tissue"])
    g_ntpm = find_col(gtex, ["nTPM"])
    g_ensembl = find_col(gtex, ["Gene"])
    gtex[g_gene] = gtex[g_gene].astype(str).str.upper()
    gtex_out = gtex[gtex[g_gene].isin(genes)].copy()
    gtex_out = gtex_out.rename(columns={
        g_gene: "gene", g_tissue: "tissue", g_ntpm: "nTPM", g_ensembl: "ensembl_gene_id"
    })
    gtex_out["data_source"] = "GTEx v10 via Human Protein Atlas v26.0"
    gtex_out.to_csv(OUT / "gtex_normal_tissue_rna_expression.csv", index=False)

    # HPA normal-tissue immunohistochemistry. This is protein staining evidence,
    # not proof of cell-surface localization.
    i_gene = find_col(ihc, ["Gene name", "Gene Name"])
    i_tissue = find_col(ihc, ["Tissue"])
    i_cell = find_col(ihc, ["Cell type"])
    i_level = find_col(ihc, ["Level"])
    i_reliability = find_col(ihc, ["Reliability"])
    i_ensembl = find_col(ihc, ["Gene"])
    ihc[i_gene] = ihc[i_gene].astype(str).str.upper()
    ihc_out = ihc[ihc[i_gene].isin(genes)].copy()
    ihc_out = ihc_out.rename(columns={
        i_gene: "gene", i_tissue: "tissue", i_cell: "cell_type",
        i_level: "protein_staining_level", i_reliability: "reliability",
        i_ensembl: "ensembl_gene_id"
    })
    ihc_out["data_source"] = "Human Protein Atlas normal-tissue IHC v26.0"
    ihc_out.to_csv(OUT / "hpa_normal_tissue_protein_ihc.csv", index=False)

    # Summaries preserve missing values rather than interpreting them as no expression.
    if not gtex_out.empty:
        gtex_summary = (
            gtex_out.groupby("gene", as_index=False)
            .agg(
                tissues_with_rna_data=("tissue", "nunique"),
                max_normal_tissue_nTPM=("nTPM", "max"),
                median_normal_tissue_nTPM=("nTPM", "median"),
                tissues_at_nTPM_ge_1=("nTPM", lambda x: int((pd.to_numeric(x, errors="coerce") >= 1).sum())),
            )
        )
    else:
        gtex_summary = pd.DataFrame(columns=[
            "gene", "tissues_with_rna_data", "max_normal_tissue_nTPM",
            "median_normal_tissue_nTPM", "tissues_at_nTPM_ge_1"
        ])

    if not ihc_out.empty:
        ihc_summary = (
            ihc_out.groupby("gene", as_index=False)
            .agg(
                tissues_with_ihc_data=("tissue", "nunique"),
                ihc_records=("tissue", "size"),
                observed_staining_levels=("protein_staining_level",
                                          lambda x: "; ".join(sorted(set(x.dropna().astype(str))))),
                reliability_annotations=("reliability",
                                         lambda x: "; ".join(sorted(set(x.dropna().astype(str))))),
            )
        )
    else:
        ihc_summary = pd.DataFrame(columns=[
            "gene", "tissues_with_ihc_data", "ihc_records",
            "observed_staining_levels", "reliability_annotations"
        ])

    summary = pd.DataFrame({"gene": genes}).merge(gtex_summary, on="gene", how="left")
    summary = summary.merge(ihc_summary, on="gene", how="left")
    summary["interpretation"] = (
        "Descriptive normal-tissue RNA/protein evidence only; not a safety classification. "
        "IHC staining does not establish plasma-membrane localization or target accessibility."
    )
    summary.to_csv(OUT / "normal_tissue_target_evidence_summary.csv", index=False)

    report = {
        "status": "COMPLETED",
        "measured_candidate_genes": genes,
        "number_of_measured_candidate_genes": len(genes),
        "sources": {
            "gtex_rna": {
                "resource": "GTEx v10 gene-level tissue RNA expression distributed through HPA",
                "hpa_version": HPA_VERSION,
                "ensembl_version": ENSEMBL_VERSION,
                "url": SOURCE_URLS["gtex_rna"],
                "fields_used": ["Gene", "Gene name", "Tissue", "nTPM"],
            },
            "normal_tissue_ihc": {
                "resource": "Human Protein Atlas normal-tissue immunohistochemistry",
                "hpa_version": HPA_VERSION,
                "ensembl_version": ENSEMBL_VERSION,
                "url": SOURCE_URLS["normal_ihc"],
                "fields_used": ["Gene", "Gene name", "Tissue", "Cell type", "Level", "Reliability"],
            },
        },
        "rows_returned": {
            "gtex_rna": int(len(gtex_out)),
            "normal_tissue_ihc": int(len(ihc_out)),
        },
        "limitations": [
            "GTEx/HPA normal-tissue data are bulk tissue-level evidence and can conceal cell-type-specific expression.",
            "IHC staining levels and reliability depend on antibody and tissue annotation; not all targets/tissues have data.",
            "IHC staining does not prove cell-surface localization, extracellular epitope accessibility, or bispecific-antibody binding.",
            "Missing data must not be interpreted as absence of expression.",
            "RNA or protein expression alone cannot establish clinical safety; this output is a triage resource, not a safety verdict.",
        ],
        "outputs": [
            str(OUT / "gtex_normal_tissue_rna_expression.csv"),
            str(OUT / "hpa_normal_tissue_protein_ihc.csv"),
            str(OUT / "normal_tissue_target_evidence_summary.csv"),
        ],
    }
    report_path = OUT / "normal_tissue_evidence_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nSTAGE 3D NORMAL-TISSUE EVIDENCE FINISHED")
    print(f"Measured genes: {len(genes)}")
    print(f"GTEx RNA rows: {len(gtex_out)}")
    print(f"HPA normal-tissue IHC rows: {len(ihc_out)}")
    print("Interpretation: descriptive evidence only; no safe/unsafe labels assigned.")
    print(f"Output folder: {OUT}")
    print(f"Report: {report_path}")

if __name__ == "__main__":
    main()
