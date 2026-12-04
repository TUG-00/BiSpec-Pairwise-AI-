import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]

EVIDENCE_FILE = (
    ROOT
    / "results"
    / "biological_evidence"
    / "processed"
    / "pair_evidence_records.json"
)


def load_evidence():
    """Load processed pair evidence."""

    if not EVIDENCE_FILE.exists():
        raise FileNotFoundError(
            f"Evidence file not found: {EVIDENCE_FILE}"
        )

    with open(EVIDENCE_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Evidence JSON must contain a list.")

    return records


def normalize_pair(target_a, target_b):
    """Normalize target order so A__B and B__A match."""

    genes = sorted([
        target_a.strip().upper(),
        target_b.strip().upper()
    ])

    return f"{genes[0]}__{genes[1]}"


def retrieve_pair_evidence(cancer, target_a, target_b):
    """
    Retrieve evidence for one cancer-specific target pair.
    """

    cancer = cancer.strip().lower()
    pair_id = normalize_pair(target_a, target_b)

    records = load_evidence()

    matches = [
        record
        for record in records
        if record.get("cancer", "").lower() == cancer
        and record.get("pair_id", "").upper() == pair_id
    ]

    if not matches:
        return {
            "found": False,
            "cancer": cancer,
            "pair_id": pair_id,
            "message": "No evidence record found for this cancer and target pair."
        }

    record = matches[0]

    # Keep the most useful pairwise evidence fields.
    pair_rows = []

    for row in record.get("pair_evidence", []):
        pair_rows.append({
            "dataset": row.get("dataset"),
            "group": row.get("group"),
            "group_column": row.get("group_column"),
            "n_cells": row.get("n_cells"),
            "double_positive_cells": row.get(
                "double_positive_cells"
            ),
            "double_positive_pct": row.get(
                "double_positive_pct"
            ),
            "jaccard_coexpression": row.get(
                "jaccard_coexpression"
            ),
            "string_score": row.get("string_score"),
            "string_evidence_present": row.get(
                "string_evidence_present"
            ),
            "evidence_scope_note": row.get(
                "evidence_scope_note"
            ),
        })

    return {
        "found": True,
        "cancer": cancer,
        "pair_id": pair_id,

        "target_a": record.get("target_a"),
        "target_b": record.get("target_b"),

        "pair_normal_tissue_index": record.get(
            "pair_normal_tissue_index"
        ),

        "pair_normal_index_available": record.get(
            "pair_normal_index_available"
        ),

        "target_activity_summary": record.get(
            "target_activity_summary"
        ),

        "pair_evidence": pair_rows,

        "training_label_status": (
            pair_rows[0].get("training_label_status")
            if pair_rows else None
        ),

        "evidence_scope": (
            pair_rows[0].get("evidence_scope_note")
            if pair_rows else None
        ),

        "interpretation_warning": (
            "Retrieved evidence is descriptive research evidence. "
            "RNA co-expression does not prove protein co-localization, "
            "surface accessibility, bispecific binding, clinical efficacy, "
            "or clinical safety."
        )
    }


def build_evidence_context(cancer, target_a, target_b):
    """
    Convert retrieved evidence into a readable context
    for a future GPT interpretation service.
    """

    evidence = retrieve_pair_evidence(
        cancer,
        target_a,
        target_b
    )

    if not evidence["found"]:
        return {
            "found": False,
            "context": evidence["message"],
            "evidence": evidence
        }

    context = {
        "cancer": evidence["cancer"],
        "target_pair": evidence["pair_id"],

        "target_a_evidence": evidence["target_a"],
        "target_b_evidence": evidence["target_b"],

        "pair_normal_tissue_index": (
            evidence["pair_normal_tissue_index"]
        ),

        "pair_normal_index_available": (
            evidence["pair_normal_index_available"]
        ),

        "target_activity": evidence["target_activity_summary"],

        "pairwise_observations": evidence["pair_evidence"],

        "training_label_status": (
            evidence["training_label_status"]
        ),

        "limitations": evidence["interpretation_warning"]
    }

    readable_context = json.dumps(
        context,
        indent=2,
        ensure_ascii=False
    )

    return {
        "found": True,
        "context": readable_context,
        "evidence": evidence
    }