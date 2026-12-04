from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

RANKING_FILE = (
    ROOT
    / "results"
    / "ml_pipeline"
    / "stage13"
    / "stage13_inference_rankings.csv"
)


class RankingService:

    def __init__(self):
        self.data = None
        self.load_data()

    def load_data(self):

        if not RANKING_FILE.exists():
            raise FileNotFoundError(
                f"Ranking dataset not found: {RANKING_FILE}"
            )

        data = pd.read_csv(RANKING_FILE)

        required_columns = [
            "pair_id",
            "_inference_group",
            "xgboost_score",
        ]

        missing = [
            column
            for column in required_columns
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Required columns missing: {missing}"
            )

        if data.empty:
            raise ValueError("Ranking dataset is empty.")

        data["_inference_group"] = (
            data["_inference_group"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        data["pair_id"] = (
            data["pair_id"]
            .astype(str)
            .str.strip()
        )

        data["xgboost_score"] = pd.to_numeric(
            data["xgboost_score"],
            errors="coerce"
        )

        if data["xgboost_score"].isna().any():
            raise ValueError(
                "Invalid or missing XGBoost scores found."
            )

        if data.duplicated(
            subset=["_inference_group", "pair_id"]
        ).any():
            raise ValueError(
                "Duplicate cancer-specific target pairs found."
            )

        # Sort each cancer group by:
        # 1. Higher XGBoost score first.
        # 2. Pair ID alphabetically for tied scores.
        #
        # This creates deterministic, unique ordinal ranks.
        data = data.sort_values(
            by=[
                "_inference_group",
                "xgboost_score",
                "pair_id",
            ],
            ascending=[
                True,
                False,
                True,
            ],
            kind="mergesort",
        ).copy()

        # Unique rank within each cancer group.
        data["rank"] = (
            data.groupby("_inference_group")
            .cumcount()
            .add(1)
            .astype(int)
        )

        # Percentile based on ordinal rank.
        # Rank 1 receives 100; last rank receives 0.
        def calculate_percentile(group):

            count = len(group)

            if count <= 1:
                return pd.Series(
                    [100.0] * count,
                    index=group.index,
                )

            return (
                (count - group["rank"])
                .div(count - 1)
                .mul(100)
                .round(2)
            )

        data["percentile"] = (
            data.groupby("_inference_group", group_keys=False)
            .apply(
                calculate_percentile,
                include_groups=False,
            )
            .reset_index(level=0, drop=True)
            .reindex(data.index)
        )

        self.data = data

    def get_cancers(self):

        cancers = []

        for cancer, group in self.data.groupby(
            "_inference_group"
        ):

            top = group.sort_values(
                ["rank"]
            ).iloc[0]

            cancers.append({
                "cancer": cancer,
                "candidate_pairs": int(len(group)),
                "top_pair": str(top["pair_id"]),
                "top_raw_score": float(top["xgboost_score"]),
            })

        return cancers

    def get_cancer_summary(self, cancer):

        group = self._get_group(cancer)

        top = group.sort_values("rank").iloc[0]

        return {
            "cancer": cancer.strip().lower(),
            "candidate_pairs": int(len(group)),
            "top_pair": str(top["pair_id"]),
            "top_raw_score": float(top["xgboost_score"]),
            "model": "XGBoost XGBRanker",
            "ranking_algorithm": "rank:pairwise",
            "score_interpretation": (
                "Raw XGBoost ranking score. "
                "Not a probability or clinical efficacy estimate."
            ),
            "ranking_note": (
                "Ranks are unique within each cancer. "
                "Tied raw scores are ordered alphabetically by pair ID."
            ),
        }

    def get_all_pairs(self, cancer):

        group = self._get_group(cancer)

        group = group.sort_values("rank")

        return self._format_records(group)

    def get_top20(self, cancer):

        group = self._get_group(cancer)

        top = (
            group.sort_values("rank")
            .head(20)
        )

        return self._format_records(top)

    def get_pair_details(self, cancer, pair_id):

        group = self._get_group(cancer)

        result = group[
            group["pair_id"] == pair_id.strip()
        ]

        if result.empty:
            raise ValueError(
                f"Pair {pair_id} not found for {cancer}."
            )

        return self._format_records(result)[0]

    def _get_group(self, cancer):

        cancer = cancer.strip().lower()

        group = self.data[
            self.data["_inference_group"] == cancer
        ].copy()

        if group.empty:
            raise ValueError(
                f"Unknown cancer type: {cancer}"
            )

        return group

    def _format_records(self, group):

        records = group.to_dict(orient="records")

        cleaned = []

        for record in records:

            item = {}

            for key, value in record.items():

                if pd.isna(value):
                    item[key] = None

                elif hasattr(value, "item"):
                    item[key] = value.item()

                else:
                    item[key] = value

            item["cancer"] = item.pop(
                "_inference_group"
            )

            item["score_note"] = (
                "Raw XGBoost XGBRanker output. "
                "Higher values indicate a higher model ranking. "
                "Not a probability."
            )

            item["rank_note"] = (
                "Unique ordinal rank within this cancer group. "
                "If raw scores are tied, pair ID alphabetical order "
                "is used as a deterministic tie-break."
            )

            item["percentile_note"] = (
                "Relative position based on ordinal rank within "
                "this cancer group; not a probability."
            )

            item.pop("xgboost_rank", None)
            item.pop("normalized_score", None)

            cleaned.append(item)

        return cleaned


ranking_service = RankingService()