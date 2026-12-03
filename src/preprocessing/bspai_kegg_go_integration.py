from pathlib import Path
import json
import time
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
CANDIDATE_FILE = (
    ROOT / "results/biological_features/candidate_targets/literature_candidate_panel.csv"
)
REPORT_DIR = ROOT / "results" / "biological_evidence"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
ORGANISM = "hsapiens"
SOURCES = ["GO:BP", "GO:MF", "GO:CC", "KEGG"]
P_VALUE_CUTOFF = 0.05


def main():
    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(
            f"Missing candidate panel: {CANDIDATE_FILE}\n"
            "Run bspai_build_candidate_target_panel.py first."
        )

    panel = pd.read_csv(CANDIDATE_FILE)
    genes = sorted(panel["gene"].dropna().astype(str).str.upper().unique())

    payload = {
        "organism": ORGANISM,
        "query": genes,
        "sources": SOURCES,
        "user_threshold": P_VALUE_CUTOFF,
        "significance_threshold_method": "g_SCS",
        "no_evidences": False,
        "domain_scope": "annotated",
    }

    print("BSPAI KEGG + GO PATHWAY INTEGRATION")
    print(f"Candidate genes submitted: {len(genes)}")
    print(f"Annotation sources: {', '.join(SOURCES)}")
    print("Connecting to g:Profiler...")

    response = requests.post(API_URL, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()

    result = data.get("result", [])
    if not isinstance(result, list):
        raise RuntimeError("Unexpected g:Profiler response: 'result' is not a list.")

    rows = []
    for item in result:
        intersection = item.get("intersection", [])
        rows.append({
            "source": item.get("source"),
            "term_id": item.get("native"),
            "term_name": item.get("name"),
            "p_value": item.get("p_value"),
            "significant": (
                float(item["p_value"]) <= P_VALUE_CUTOFF
                if item.get("p_value") is not None else False
            ),
            "query_size": item.get("query_size"),
            "term_size": item.get("term_size"),
            "intersection_size": item.get("intersection_size"),
            "intersection_genes": ";".join(map(str, intersection)),
            "precision": item.get("precision"),
            "recall": item.get("recall"),
            "source_url": (
                "https://biit.cs.ut.ee/gprofiler/gost"
            ),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["source", "p_value"], na_position="last")

    all_file = REPORT_DIR / "kegg_go_candidate_panel_enrichment.csv"
    df.to_csv(all_file, index=False)

    # Separate GO and KEGG tables for convenient downstream use.
    if not df.empty:
        df[df["source"].astype(str).str.startswith("GO:")].to_csv(
            REPORT_DIR / "go_functional_evidence.csv", index=False
        )
        df[df["source"].astype(str) == "KEGG"].to_csv(
            REPORT_DIR / "kegg_pathway_evidence.csv", index=False
        )
    else:
        pd.DataFrame(columns=[
            "source", "term_id", "term_name", "p_value", "significant",
            "query_size", "term_size", "intersection_size",
            "intersection_genes", "precision", "recall", "source_url"
        ]).to_csv(REPORT_DIR / "go_functional_evidence.csv", index=False)
        pd.DataFrame(columns=[
            "source", "term_id", "term_name", "p_value", "significant",
            "query_size", "term_size", "intersection_size",
            "intersection_genes", "precision", "recall", "source_url"
        ]).to_csv(REPORT_DIR / "kegg_pathway_evidence.csv", index=False)

    report = {
        "status": "COMPLETED",
        "analysis_type": "Exploratory over-representation analysis of the literature-informed candidate panel",
        "organism": ORGANISM,
        "candidate_genes_submitted": genes,
        "candidate_gene_count": len(genes),
        "annotation_sources_requested": SOURCES,
        "significance_method": "g:SCS",
        "user_threshold": P_VALUE_CUTOFF,
        "result_count": len(rows),
        "significant_result_count": int(df["significant"].sum()) if not df.empty else 0,
        "files": {
            "combined": str(all_file),
            "kegg": str(REPORT_DIR / "kegg_pathway_evidence.csv"),
            "go": str(REPORT_DIR / "go_functional_evidence.csv"),
        },
        "data_source": {
            "name": "g:Profiler",
            "api": API_URL,
            "website": "https://biit.cs.ut.ee/gprofiler/",
            "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "critical_interpretation_limits": [
            "This is exploratory enrichment of a preselected 17-gene candidate panel, not an unbiased genome-wide discovery analysis.",
            "A small, preselected panel can produce low-powered or selection-biased enrichment results.",
            "No significant terms does not mean the genes lack biological function.",
            "Enrichment does not prove direct interaction, same-cell surface localization, therapeutic efficacy, or safety.",
            "The same candidate panel is shared across the three harmonized datasets; this analysis is not cancer-specific differential pathway activity.",
            "Do not use these enrichment results as pairwise training labels.",
        ],
    }

    report_file = REPORT_DIR / "kegg_go_integration_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\nKEGG + GO INTEGRATION FINISHED")
    print(f"Terms returned: {len(rows)}")
    print(f"Terms passing p <= {P_VALUE_CUTOFF}: {report['significant_result_count']}")
    print(f"Output folder: {REPORT_DIR}")
    print(f"Report: {report_file}")


if __name__ == "__main__":
    main()
