from pathlib import Path
import math
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

EVIDENCE_FILE = (
    ROOT
    / "results"
    / "biological_evidence"
    / "integrated_pair_evidence"
    / "cancer_specific_integrated_pair_evidence.csv"
)


class EvidenceService:

    def __init__(self):
        self.data = None
        self.load_data()

    def load_data(self):

        if not EVIDENCE_FILE.exists():
            raise FileNotFoundError(
                f"Evidence file not found: {EVIDENCE_FILE}"
            )

        data = pd.read_csv(EVIDENCE_FILE)

        required = [
            "cancer",
            "gene_a",
            "gene_b",
            "double_positive_pct",
            "jaccard_coexpression",
            "string_score",
            "string_evidence_present",
            "training_label_status",
            "evidence_scope_note"
        ]

        missing = [
            column for column in required
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Evidence columns missing: {missing}"
            )

        data["cancer"] = (
            data["cancer"].astype(str).str.strip().str.lower()
        )

        data["gene_a"] = (
            data["gene_a"].astype(str).str.strip().str.upper()
        )

        data["gene_b"] = (
            data["gene_b"].astype(str).str.strip().str.upper()
        )

        self.data = data

    @staticmethod
    def _clean_value(value):

        if value is None:
            return None

        if hasattr(value, "item"):
            value = value.item()

        if pd.isna(value):
            return None

        if isinstance(value, float) and not math.isfinite(value):
            return None

        return value

    def get_pair_evidence(self, cancer, gene_1, gene_2):

        cancer = cancer.strip().lower()

        genes = sorted([
            gene_1.strip().upper(),
            gene_2.strip().upper()
        ])

        group = self.data[
            (self.data["cancer"] == cancer) &
            (
                (
                    (self.data["gene_a"] == genes[0]) &
                    (self.data["gene_b"] == genes[1])
                ) |
                (
                    (self.data["gene_a"] == genes[1]) &
                    (self.data["gene_b"] == genes[0])
                )
            )
        ]

        if group.empty:
            return {
                "evidence_available": False,
                "message": (
                    "No matching integrated biological evidence "
                    "was found for this cancer and target pair."
                ),
                "cancer": cancer,
                "pair_id": "__".join(genes),
                "records": []
            }

        records = []

        for record in group.to_dict(orient="records"):

            cleaned_record = {
                key: self._clean_value(value)
                for key, value in record.items()
            }

            records.append(cleaned_record)

        return {
            "evidence_available": True,
            "cancer": cancer,
            "pair_id": "__".join(genes),
            "record_count": len(records),
            "records": records,
            "interpretation": (
                "These are observational biological evidence records. "
                "They do not establish clinical efficacy, safety, "
                "physical binding, or bispecific antibody compatibility."
            )
        }


evidence_service = EvidenceService()