import random

from backend.app.services.ranking_service import ranking_service


class ComparisonService:

    def get_random_pairs(self, cancer: str):

        pairs = ranking_service.get_all_pairs(cancer)

        if len(pairs) < 2:
            raise ValueError(
                "At least two candidate pairs are required."
            )

        selected = random.sample(pairs, 2)

        return {
            "cancer": cancer.lower(),
            "selection_method": "random",
            "pairs": selected
        }

    def compare_pairs(
        self,
        cancer: str,
        pair1: str,
        pair2: str
    ):

        if pair1 == pair2:
            raise ValueError(
                "Please select two different target pairs."
            )

        first = ranking_service.get_pair_details(
            cancer,
            pair1
        )

        second = ranking_service.get_pair_details(
            cancer,
            pair2
        )

        score1 = float(first["xgboost_score"])
        score2 = float(second["xgboost_score"])

        if score1 > score2:
            winner = pair1
            comparison = "first_pair_higher_score"

        elif score2 > score1:
            winner = pair2
            comparison = "second_pair_higher_score"

        else:
            winner = None
            comparison = "tie"

        return {
            "cancer": cancer.lower(),
            "comparison": comparison,
            "higher_scoring_pair": winner,
            "pair1": {
                "pair_id": pair1,
                "raw_score": score1,
                "normalized_score": first[
                    "normalized_score"
                ],
                "rank": first["xgboost_rank"]
            },
            "pair2": {
                "pair_id": pair2,
                "raw_score": score2,
                "normalized_score": second[
                    "normalized_score"
                ],
                "rank": second["xgboost_rank"]
            },
            "interpretation": (
                "Scores are relative model ranking scores, "
                "not probabilities of clinical efficacy or safety. "
                "Equal raw scores represent a tie."
            )
        }


comparison_service = ComparisonService()