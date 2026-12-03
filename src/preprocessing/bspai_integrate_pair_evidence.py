from pathlib import Path
import json
import itertools
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAND = ROOT / "results/biological_features/candidate_targets"
PAIR_DIR = ROOT / "results/biological_features/pairwise_coexpression"
BIO = ROOT / "results/biological_evidence"
CONTEXT = BIO / "cancer_context"
SAFETY = BIO / "normal_tissue_safety"
OUT = BIO / "integrated_pair_evidence"
OUT.mkdir(parents=True, exist_ok=True)

CANCERS = ["liver", "breast", "colorectal"]

def read_csv(path, required=True):
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required input not found: {path}")
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)

def col(df, names, required=True):
    lower = {str(c).strip().lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    if required:
        raise ValueError(
            f"Could not find a column matching {names}. Available columns: {list(df.columns)}"
        )
    return None

def gene_set():
    sets = []
    for cancer in CANCERS:
        f = CAND / f"{cancer}_candidate_target_expression.csv"
        df = read_csv(f)
        gc = col(df, ["gene"])
        sets.append(set(df[gc].astype(str).str.upper().unique()))
    return sorted(set.intersection(*sets))

def normalize_pair_table(df):
    if df.empty:
        return df
    a = col(df, ["gene_a", "target_a", "gene1", "gene_1", "gene_a_symbol"], False)
    b = col(df, ["gene_b", "target_b", "gene2", "gene_2", "gene_b_symbol"], False)
    if a is None or b is None:
        raise ValueError(f"Pairwise file has no recognizable pair columns: {list(df.columns)}")
    df = df.copy()
    df["gene_a"] = df[a].astype(str).str.upper()
    df["gene_b"] = df[b].astype(str).str.upper()
    # Standardize common pair-level metrics while retaining original columns.
    aliases = {
        "n_cells": ["n_cells", "cell_count", "total_cells"],
        "double_positive_cells": ["double_positive_cells", "both_positive_cells", "n_both_positive", "both_positive"],
        "double_positive_pct": ["double_positive_pct", "pct_double_positive", "both_positive_pct", "pct_both_positive"],
        "jaccard": ["jaccard", "jaccard_index"],
        "group_column": ["group_column", "grouping", "group_by"],
        "group": ["group", "group_name", "group_label"],
    }
    for standard, options in aliases.items():
        source = col(df, options, False)
        if source is not None:
            df[standard] = df[source]
    return df

def normalize_string(df):
    if df.empty:
        return df
    # STRING export schema observed in this project:
    # protein_A, protein_B, combined_score, plus STRING identifiers and evidence channels.
    a = col(df, ["preferredName_A", "protein_A", "gene_a", "protein1", "node1"], False)
    b = col(df, ["preferredName_B", "protein_B", "gene_b", "protein2", "node2"], False)
    if a is None or b is None:
        raise ValueError(f"Could not identify STRING interaction endpoint columns: {list(df.columns)}")
    score = col(df, ["combined_score", "score", "combined score"], False)
    out = pd.DataFrame({
        "gene_a": df[a].astype(str).str.upper(),
        "gene_b": df[b].astype(str).str.upper(),
    })
    out["string_score"] = pd.to_numeric(df[score], errors="coerce") if score else np.nan
    out["string_evidence_present"] = True
    return out

def normalize_pathway(df):
    if df.empty:
        return df

    gene_col = col(df, ["gene", "Gene", "query", "input"], False)

    intersections_col = col(
        df,
        [
            "intersections",
            "intersection",
            "intersection_genes",
            "overlap_genes"
        ],
        False
    )

    term = col(df, ["term_name", "name", "term", "native"], False)
    source = col(df, ["source", "database"], False)
    p = col(
        df,
        ["p_value", "p_value_adjusted", "adjusted_p_value"],
        False
    )

    if gene_col is not None:
        out = pd.DataFrame({
            "gene": df[gene_col].astype(str).str.upper()
        })

        out["pathway_term"] = (
            df[term].astype(str) if term else "term_not_available"
        )

        out["pathway_source"] = (
            df[source].astype(str) if source else "source_not_available"
        )

        out["pathway_p_value_field"] = (
            pd.to_numeric(df[p], errors="coerce") if p else np.nan
        )

        return out

    if intersections_col is not None:
        records = []

        for _, row in df.iterrows():
            raw = row[intersections_col]

            if pd.isna(raw):
                continue

            tokens = str(raw).replace(",", ";").split(";")

            for token in tokens:
                gene = token.strip().upper()

                if gene:
                    records.append({
                        "gene": gene,
                        "pathway_term": (
                            str(row[term])
                            if term else "term_not_available"
                        ),
                        "pathway_source": (
                            str(row[source])
                            if source else "source_not_available"
                        ),
                        "pathway_p_value_field": (
                            pd.to_numeric(row[p], errors="coerce")
                            if p else np.nan
                        ),
                    })

        return pd.DataFrame(records)

    raise ValueError(
        "Could not identify gene or intersection_genes column. "
        f"Available columns: {list(df.columns)}"
    )

def canonicalize_pairs(df, a_col="gene_a", b_col="gene_b"):
    # Preserve both original endpoints while sorting each unordered pair.
    left = df[a_col].astype(str).str.upper()
    right = df[b_col].astype(str).str.upper()
    df = df.copy()
    df[a_col] = np.where(left <= right, left, right)
    df[b_col] = np.where(left <= right, right, left)
    return df

def main():
    genes = gene_set()
    if len(genes) < 2:
        raise RuntimeError("Fewer than two common measured candidate genes were found.")
    pairs = [tuple(sorted(x)) for x in itertools.combinations(genes, 2)]
    pair_frame = pd.DataFrame(pairs, columns=["gene_a", "gene_b"])

    # Target-level normal tissue evidence.
    safety = read_csv(SAFETY / "normal_tissue_target_evidence_summary.csv")
    safety_gene = col(safety, ["gene"])
    safety = safety.copy()
    safety[safety_gene] = safety[safety_gene].astype(str).str.upper()
    safety = safety.rename(columns={safety_gene: "gene"})
    safety = safety.drop_duplicates("gene")
    safety_cols = [c for c in safety.columns if c != "gene"]

    # Enrichment results are gene-to-term evidence, not pair labels.
    enrichment_candidates = [
        BIO / "kegg_go_candidate_panel_enrichment.csv",
        BIO / "kegg_pathway_evidence.csv",
        BIO / "go_functional_evidence.csv",
    ]
    enrichment_frames = []
    for f in enrichment_candidates:
        d = read_csv(f, required=False)
        if not d.empty:
            try:
                enrichment_frames.append(normalize_pathway(d))
            except ValueError as exc:
                print(f"Could not parse enrichment file {f.name}: {exc}")
                raise
    enrichment = pd.concat(enrichment_frames, ignore_index=True) if enrichment_frames else pd.DataFrame(
        columns=["gene", "pathway_term", "pathway_source", "pathway_p_value_field"]
    )
    if not enrichment.empty:
        enrichment = enrichment[enrichment["gene"].isin(genes)]
        enrichment_summary = enrichment.groupby("gene", as_index=False).agg(
            enrichment_term_count=("pathway_term", "nunique"),
            enrichment_sources=("pathway_source", lambda x: "; ".join(sorted(set(x.dropna().astype(str))))),
            enrichment_terms=("pathway_term", lambda x: "; ".join(sorted(set(x.dropna().astype(str))))),
        )
    else:
        enrichment_summary = pd.DataFrame(columns=[
            "gene", "enrichment_term_count", "enrichment_sources", "enrichment_terms"
        ])

    # STRING protein association edges.
    string_raw = read_csv(BIO / "protein_interactions.csv", required=False)
    string_edges = normalize_string(string_raw) if not string_raw.empty else pd.DataFrame(
        columns=["gene_a", "gene_b", "string_score", "string_evidence_present"]
    )
    string_edges = canonicalize_pairs(string_edges)
    string_edges = string_edges.groupby(["gene_a", "gene_b"], as_index=False).agg(
        string_score=("string_score", "max"),
        string_evidence_present=("string_evidence_present", "max"),
    )

    outputs = []
    input_inventory = {}
    for cancer in CANCERS:
        # Pairwise co-expression: preserve all available grouping strata.
        pfile = PAIR_DIR / f"{cancer}_pairwise_coexpression.csv"
        p = normalize_pair_table(read_csv(pfile))
        p = canonicalize_pairs(p)
        p = p[p["gene_a"].isin(genes) & p["gene_b"].isin(genes)]
        p["cancer"] = cancer
        p["pairwise_coexpression_evidence"] = True

        # Candidate gene expression summary, retaining source grouping dimensions.
        expr = read_csv(CAND / f"{cancer}_candidate_target_expression.csv")
        eg = col(expr, ["gene"])
        expr[eg] = expr[eg].astype(str).str.upper()
        # The expression file has group-specific rows. Preserve original fields and aggregate
        # to per-gene descriptive summaries for joining to both pair members.
        mean_col = col(expr, ["mean_log1p_expression", "mean_expression", "mean_expr"], False)
        pct_col = col(expr, ["pct_cells_expressing", "percent_expressing", "pct_expressing"], False)
        if mean_col is None or pct_col is None:
            raise ValueError(f"Expression metrics not recognized in {cancer} candidate file: {list(expr.columns)}")
        expr[mean_col] = pd.to_numeric(expr[mean_col], errors="coerce")
        expr[pct_col] = pd.to_numeric(expr[pct_col], errors="coerce")
        gene_expr = expr.groupby(eg, as_index=False).agg(
            cancer_mean_log1p_expression=(mean_col, "mean"),
            cancer_mean_pct_cells_expressing=(pct_col, "mean"),
            expression_group_rows=(mean_col, "count"),
        ).rename(columns={eg: "gene"})

        # Add separate A and B target-level features.
        for side in ["a", "b"]:
            gexpr = gene_expr.rename(columns={
                "gene": f"gene_{side}",
                "cancer_mean_log1p_expression": f"{side}_mean_log1p_expression",
                "cancer_mean_pct_cells_expressing": f"{side}_mean_pct_cells_expressing",
                "expression_group_rows": f"{side}_expression_group_rows",
            })
            p = p.merge(gexpr, on=f"gene_{side}", how="left")

            gsafety = safety.rename(columns={"gene": f"gene_{side}"})
            gsafety = gsafety.rename(columns={c: f"{side}_normal_{c}" for c in safety_cols})
            p = p.merge(gsafety, on=f"gene_{side}", how="left")

            genrich = enrichment_summary.rename(columns={"gene": f"gene_{side}"})
            genrich = genrich.rename(columns={
                c: f"{side}_{c}" for c in enrichment_summary.columns if c != "gene"
            })
            p = p.merge(genrich, on=f"gene_{side}", how="left")

        p = p.merge(string_edges, on=["gene_a", "gene_b"], how="left")
        p["string_evidence_present"] = p["string_evidence_present"].fillna(False)
        p["evidence_scope_note"] = (
            "Descriptive evidence integration only. STRING functional association is not necessarily "
            "physical binding; RNA co-expression is not proof of protein co-localization or surface accessibility."
        )
        p["training_label_status"] = "NO_VALIDATED_PAIRWISE_TRAINING_LABEL"
        outputs.append(p)
        input_inventory[cancer] = {
            "pairwise_rows": int(len(p)),
            "pairwise_file": str(pfile),
            "expression_rows": int(len(expr)),
        }

    combined = pd.concat(outputs, ignore_index=True, sort=False)
    combined_path = OUT / "cancer_specific_integrated_pair_evidence.csv"
    combined.to_csv(combined_path, index=False)

    # A compact pair-level overview across cancer contexts.
    overview_cols = [
        "cancer", "gene_a", "gene_b", "n_cells",
        "double_positive_cells", "double_positive_pct", "jaccard",
        "a_mean_log1p_expression", "b_mean_log1p_expression",
        "a_mean_pct_cells_expressing", "b_mean_pct_cells_expressing",
        "string_score", "string_evidence_present",
        "a_enrichment_term_count", "b_enrichment_term_count",
        "training_label_status",
    ]
    available = [c for c in overview_cols if c in combined.columns]
    combined[available].to_csv(OUT / "integrated_pair_evidence_overview.csv", index=False)

    report = {
        "status": "COMPLETED",
        "measured_candidate_genes_common_to_all_three_cancers": genes,
        "number_of_measured_candidate_genes": len(genes),
        "number_of_unique_unordered_pairs": len(pairs),
        "cancer_context_rows": int(len(combined)),
        "inputs": input_inventory,
        "evidence_sources": {
            "cancer_expression": "Candidate-target expression summaries from each cancer dataset",
            "same_cell_coexpression": "Pairwise co-expression tables from each cancer dataset",
            "kegg_go": "Existing g:Profiler enrichment outputs; candidate panel enrichment is gene-level context, not pair-specific validation",
            "string": "Existing STRING functional protein association table; association is not necessarily physical interaction",
            "normal_tissue": "GTEx/HPA target-level normal tissue summary; no pairwise safety label inferred",
        },
        "limitations": [
            "No validated pairwise efficacy or clinical outcome labels are available; no model training labels are created.",
            "This is evidence integration, not a calibrated target-pair score or final ranking.",
            "Cancer expression summary averages across grouping strata and is a compact overview; the full pairwise file retains group-specific co-expression rows.",
            "KEGG/GO enrichment was run on the original 20-gene candidate panel, including three genes not measured in the harmonized scRNA-seq intersection. Enrichment terms are attached at gene level only where the gene is in the measured intersection; do not interpret them as cancer-specific pathway activation.",
            "STRING functional associations do not prove direct physical binding or bispecific feasibility.",
            "GTEx/HPA normal tissue expression/staining does not establish safety, and missing evidence is not absence of expression.",
            "Breast lacks a normal control; colorectal is single-patient descriptive; liver T/N coding requires source validation.",
        ],
        "outputs": [str(combined_path), str(OUT / "integrated_pair_evidence_overview.csv")],
    }
    report_path = OUT / "integrated_pair_evidence_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nSTAGE 4A BIOLOGICAL EVIDENCE INTEGRATION FINISHED")
    print(f"Measured candidate genes: {len(genes)}")
    print(f"Unique unordered pairs per cancer: {len(pairs)}")
    print(f"Integrated cancer-specific rows: {len(combined)}")
    print(f"Output folder: {OUT}")
    print(f"Report: {report_path}")
    print("No pairwise training labels, calibrated scores, or final rankings were generated.")

if __name__ == "__main__":
    main()
