from pathlib import Path
import json
import time
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL_FILE = ROOT / "results/biological_features/candidate_targets/literature_candidate_panel.csv"
OUT = ROOT / "results/biological_evidence"
OUT.mkdir(parents=True, exist_ok=True)

STRING_URL = "https://string-db.org/api/tsv/network"
SPECIES = 9606
MIN_SCORE = 400  # STRING combined score threshold: 0.400
CALLER_IDENTITY = "BSPAI_research_project"


def main():
    if not PANEL_FILE.exists():
        raise FileNotFoundError(
            f"Candidate panel not found: {PANEL_FILE}\n"
            "Run bspai_build_candidate_target_panel.py first."
        )

    panel = pd.read_csv(PANEL_FILE)
    genes = sorted(panel["gene"].dropna().astype(str).str.upper().unique())
    if len(genes) < 2:
        raise ValueError("At least two candidate genes are required.")

    print("BSPAI STRING PROTEIN-ASSOCIATION ANALYSIS")
    print(f"Candidate panel genes submitted: {len(genes)}")
    print(f"Organism: Homo sapiens ({SPECIES})")
    print(f"Minimum STRING combined score: {MIN_SCORE}")
    print("Connecting to STRING...")

    params = {
        "identifiers": "\r".join(genes),
        "species": SPECIES,
        "required_score": MIN_SCORE,
        "network_type": "functional",
        "caller_identity": CALLER_IDENTITY,
        "add_nodes": 0,
    }

    response = requests.get(STRING_URL, params=params, timeout=120)
    response.raise_for_status()

    raw_file = OUT / "string_candidate_panel_raw.tsv"
    raw_file.write_text(response.text, encoding="utf-8")

    from io import StringIO
    if response.text.strip():
        df = pd.read_csv(StringIO(response.text), sep="\t")
    else:
        df = pd.DataFrame()

    # STRING returns one row per association; preserve all available score columns.
    if not df.empty:
        rename = {
            "preferredName_A": "protein_A",
            "preferredName_B": "protein_B",
            "stringId_A": "string_id_A",
            "stringId_B": "string_id_B",
            "score": "combined_score",
        }
        df = df.rename(columns=rename)

        # Keep only unique unordered pairs.
        if {"protein_A", "protein_B"}.issubset(df.columns):
            pair_keys = df.apply(
                lambda r: tuple(sorted([str(r["protein_A"]), str(r["protein_B"])])),
                axis=1
            )
            df["_pair_key"] = pair_keys
            df = df.drop_duplicates("_pair_key").drop(columns=["_pair_key"])

        df.to_csv(OUT / "protein_interactions.csv", index=False)
    else:
        df.to_csv(OUT / "protein_interactions.csv", index=False)

    report = {
        "status": "COMPLETED",
        "database": "STRING",
        "database_version": "STRING API endpoint v12",
        "organism": "Homo sapiens",
        "species_taxonomy_id": SPECIES,
        "candidate_genes_submitted": genes,
        "candidate_gene_count": len(genes),
        "network_type": "functional",
        "minimum_combined_score": MIN_SCORE,
        "interaction_rows_returned": int(len(df)),
        "files": {
            "interactions_csv": str(OUT / "protein_interactions.csv"),
            "raw_response_tsv": str(raw_file),
        },
        "source": {
            "api_endpoint": STRING_URL,
            "website": "https://string-db.org/",
            "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "interpretation_limits": [
            "STRING functional associations include direct and indirect evidence; they are not proof of direct physical binding.",
            "A STRING edge does not establish that two proteins are co-expressed in the same cell.",
            "A STRING edge does not establish extracellular accessibility, bispecific feasibility, safety, or efficacy.",
            "Absence of an edge at this threshold is not proof that no biological relationship exists.",
            "This query uses the full 20-gene literature panel. The earlier dataset intersection found 17 panel genes in each harmonized dataset; three genes were not measured and must not be treated as observed in the scRNA-seq data.",
            "STRING results are general human protein associations, not cancer-specific evidence.",
        ],
    }

    report_file = OUT / "protein_interaction_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\nSTRING ANALYSIS FINISHED")
    print(f"Interaction rows returned: {len(df)}")
    print(f"Interactions CSV: {OUT / 'protein_interactions.csv'}")
    print(f"Raw response: {raw_file}")
    print(f"Report: {report_file}")
    print("STRING associations are not necessarily direct physical interactions.")


if __name__ == "__main__":
    main()
