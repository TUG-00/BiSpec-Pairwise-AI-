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

        # Calculate ranks separately for each cancer.
        # Higher raw XGBoost score = better rank.
        data["rank"] = (
            data.groupby("_inference_group")["xgboost_score"]
            .rank(method="min", ascending=False)
            .astype(int)
        )

        # Percentile: relative position within each cancer group.
        # Highest score receives 100; lowest receives 0.
        def calculate_percentile(scores):

            count = len(scores)

            if count <= 1:
                return pd.Series(
                    [100.0] * count,
                    index=scores.index
                )

            return (
                scores.rank(method="average", ascending=True)
                .sub(1)
                .div(count - 1)
                .mul(100)
                .round(2)
            )

        data["percentile"] = (
            data.groupby("_inference_group")["xgboost_score"]
            .transform(calculate_percentile)
        )

        self.data = data

    def get_cancers(self):

        cancers = []

        for cancer, group in self.data.groupby(
            "_inference_group"
        ):

            top = group.sort_values(
                ["rank", "pair_id"]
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

        top = group.sort_values(
            ["rank", "pair_id"]
        ).iloc[0]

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
        }

    def get_all_pairs(self, cancer):

        group = self._get_group(cancer)

        group = group.sort_values(
            ["rank", "pair_id"],
            ascending=[True, True]
        )

        return self._format_records(group)

    def get_top20(self, cancer):

        group = self._get_group(cancer)

        top = (
            group.sort_values(
                ["rank", "pair_id"],
                ascending=[True, True]
            )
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

        records = group.to_dict(
            orient="records"
        )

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

            # Explain the raw score.
            item["score_note"] = (
                "Raw XGBoost XGBRanker output. "
                "Higher values indicate higher model ranking. "
                "Not a probability."
            )

            item["rank_note"] = (
                "Competition ranking: tied raw scores receive "
                "the same rank."
            )

            item["percentile_note"] = (
                "Relative percentile within this cancer group; "
                "not a probability."
            )

            # Remove the old model-generated rank if present.
            item.pop("xgboost_rank", None)

            # Remove the old misleading normalized score.
            item.pop("normalized_score", None)

            cleaned.append(item)

        return cleaned


ranking_service = RankingService()
