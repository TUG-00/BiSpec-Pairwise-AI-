import json
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import ndcg_score
from xgboost import XGBRanker


warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage9"
OUTPUT_DIR = ROOT / "results" / "ml_pipeline" / "stage10"

MODEL_FILE = INPUT_DIR / "xgboost_pairwise_model.json"
TRAINING_FILE = INPUT_DIR / "training_data.csv"
PREDICTIONS_FILE = INPUT_DIR / "xgboost_pairwise_predictions.csv"
RANKINGS_FILE = INPUT_DIR / "xgboost_pairwise_rankings.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_column(df, candidates):
    lookup = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def load_csv(path, required=True):
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required file not found: {path}")
        return None

    return pd.read_csv(path)


def safe_float(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else np.nan
    except (TypeError, ValueError):
        return np.nan


def evaluate_group(group, group_name, relevance_col, score_col):
    data = group[[relevance_col, score_col]].copy()

    data[relevance_col] = pd.to_numeric(
        data[relevance_col], errors="coerce"
    )
    data[score_col] = pd.to_numeric(
        data[score_col], errors="coerce"
    )

    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    result = {
        "ranking_group": str(group_name),
        "records": int(len(data)),
        "unique_relevance_grades": int(
            data[relevance_col].nunique()
        ),
        "ndcg_at_5": np.nan,
        "ndcg_at_10": np.nan,
        "spearman_correlation": np.nan,
        "kendall_correlation": np.nan,
        "pairwise_concordance": np.nan,
        "evaluable_pairs": 0,
    }

    if len(data) < 2:
        return result

    relevance = data[relevance_col].to_numpy(dtype=float)
    scores = data[score_col].to_numpy(dtype=float)

    if np.unique(relevance).size > 1:
        for k in [5, 10]:
            try:
                result[f"ndcg_at_{k}"] = float(
                    ndcg_score(
                        [relevance],
                        [scores],
                        k=min(k, len(data))
                    )
                )
            except Exception:
                pass

        try:
            correlation = spearmanr(relevance, scores)
            result["spearman_correlation"] = safe_float(
                correlation.statistic
            )
        except Exception:
            pass

        try:
            correlation = kendalltau(relevance, scores)
            result["kendall_correlation"] = safe_float(
                correlation.statistic
            )
        except Exception:
            pass

    concordant = 0
    discordant = 0
    evaluable = 0

    for i, j in itertools.combinations(range(len(data)), 2):
        relevance_difference = relevance[i] - relevance[j]

        if relevance_difference == 0:
            continue

        score_difference = scores[i] - scores[j]

        if score_difference == 0:
            continue

        evaluable += 1

        if relevance_difference * score_difference > 0:
            concordant += 1
        else:
            discordant += 1

    if evaluable:
        result["pairwise_concordance"] = (
            concordant / evaluable
        )
        result["evaluable_pairs"] = evaluable

    return result


def main():
    print("=" * 65)
    print("BSPAI STAGE 10 - XGBOOST PAIRWISE RANKING EVALUATION")
    print("=" * 65)

    print("\n1. Loading Stage 9 outputs...")

    training = load_csv(TRAINING_FILE)
    predictions = load_csv(PREDICTIONS_FILE)
    rankings = load_csv(RANKINGS_FILE, required=False)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained XGBoost model not found: {MODEL_FILE}"
        )

    print(f"Training records: {len(training)}")
    print(f"Prediction records: {len(predictions)}")

    print("\n2. Verifying saved XGBoost model...")

    model = XGBRanker()
    model.load_model(str(MODEL_FILE))

    print("Saved XGBoost model loaded successfully.")

    print("\n3. Identifying evaluation columns...")

    relevance_col = find_column(
        training,
        ["relevance", "label", "target", "relevance_label"]
    )

    if relevance_col is None:
        raise ValueError(
            "Could not identify relevance labels in training_data.csv."
        )

    prediction_score_col = find_column(
        predictions,
        [
            "xgboost_score",
            "prediction",
            "predicted_score",
            "score",
            "rank_score",
        ]
    )

    if prediction_score_col is None:
        raise ValueError(
            "Could not identify XGBoost prediction scores in "
            "xgboost_pairwise_predictions.csv."
        )

    group_candidates = [
        "cancer_context",
        "cancer_type",
        "cancer",
        "query_id",
        "group_id",
        "ranking_group",
    ]

    training_group_col = find_column(training, group_candidates)
    prediction_group_col = find_column(predictions, group_candidates)

    if training_group_col is None:
        raise ValueError(
            "No cancer or ranking-group column found in training data."
        )

    if prediction_group_col is None:
        raise ValueError(
            "No cancer or ranking-group column found in predictions."
        )

    print(f"Relevance column: {relevance_col}")
    print(f"Prediction score column: {prediction_score_col}")
    print(f"Training group column: {training_group_col}")
    print(f"Prediction group column: {prediction_group_col}")

    print("\n4. Identifying pair identifiers...")

    pair_candidates = [
        "pair_id",
        "target_pair",
        "pair",
        "candidate_pair",
    ]

    training_pair_col = find_column(training, pair_candidates)
    prediction_pair_col = find_column(predictions, pair_candidates)

    if training_pair_col and prediction_pair_col:
        training["_evaluation_pair_key"] = (
            training[training_pair_col].astype(str)
        )
        predictions["_evaluation_pair_key"] = (
            predictions[prediction_pair_col].astype(str)
        )

        training["_evaluation_group_key"] = (
            training[training_group_col].astype(str)
        )
        predictions["_evaluation_group_key"] = (
            predictions[prediction_group_col].astype(str)
        )

        merge_keys = [
            "_evaluation_group_key",
            "_evaluation_pair_key",
        ]

        merged = training.merge(
            predictions[
                merge_keys + [prediction_score_col]
            ],
            on=merge_keys,
            how="inner",
            validate="one_to_one"
        )

    elif len(training) == len(predictions):
        print(
            "Pair identifiers unavailable. Using row order because "
            "Stage 9 generated both files from the same records."
        )

        merged = training.copy()
        merged["_evaluation_score"] = pd.to_numeric(
            predictions[prediction_score_col],
            errors="coerce"
        )
        prediction_score_col = "_evaluation_score"

    else:
        raise ValueError(
            "Cannot safely match training records to predictions. "
            "Pair identifiers are missing and row counts differ."
        )

    print(f"Matched evaluation records: {len(merged)}")

    if len(merged) == 0:
        raise ValueError(
            "No matching records between training data and predictions."
        )

    merged[relevance_col] = pd.to_numeric(
        merged[relevance_col], errors="coerce"
    )

    merged[prediction_score_col] = pd.to_numeric(
        merged[prediction_score_col], errors="coerce"
    )

    merged = merged.replace([np.inf, -np.inf], np.nan)

    merged = merged.dropna(
        subset=[
            relevance_col,
            prediction_score_col,
            training_group_col,
        ]
    )

    if merged.empty:
        raise ValueError("No valid records remain for evaluation.")

    print("\n5. Evaluating each cancer ranking group...")

    group_results = []

    for group_name, group in merged.groupby(
        training_group_col,
        dropna=False
    ):
        metrics = evaluate_group(
            group,
            group_name,
            relevance_col,
            prediction_score_col
        )

        group_results.append(metrics)

        print(
            f"{group_name}: "
            f"records={metrics['records']}, "
            f"NDCG@10={metrics['ndcg_at_10']}, "
            f"concordance={metrics['pairwise_concordance']}"
        )

    group_metrics = pd.DataFrame(group_results)

    print("\n6. Creating overall descriptive metrics...")

    overall_metrics = evaluate_group(
        merged,
        "ALL_GROUPS_COMBINED",
        relevance_col,
        prediction_score_col
    )

    # Overall metrics are descriptive only. Ranking groups are
    # evaluated separately above because cross-cancer scores
    # should not be interpreted as directly comparable.

    print("\n7. Creating ranked evaluation table...")

    merged["_evaluation_rank"] = merged.groupby(
        training_group_col
    )[prediction_score_col].rank(
        method="first",
        ascending=False
    )

    merged = merged.sort_values(
        [training_group_col, "_evaluation_rank"]
    )

    top_columns = [
        training_group_col,
        prediction_score_col,
        relevance_col,
        "_evaluation_rank",
    ]

    if training_pair_col:
        top_columns.insert(1, training_pair_col)

    ranked_output = merged[
        [c for c in top_columns if c in merged.columns]
    ].copy()

    print("\n8. Auditing relevance-label coverage...")

    label_distribution = (
        merged[relevance_col]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    group_count = int(
        merged[training_group_col].nunique()
    )

    group_sizes = (
        merged.groupby(training_group_col)
        .size()
        .to_dict()
    )

    print(f"Ranking groups: {group_count}")
    print(f"Label distribution: {label_distribution}")
    print(f"Group sizes: {group_sizes}")

    print("\n9. Saving evaluation outputs...")

    group_metrics.to_csv(
        OUTPUT_DIR / "group_metrics.csv",
        index=False
    )

    ranked_output.to_csv(
        OUTPUT_DIR / "evaluated_rankings.csv",
        index=False
    )

    merged.to_csv(
        OUTPUT_DIR / "evaluation_records.csv",
        index=False
    )

    report = {
        "stage": 10,
        "stage_name": "XGBoost Pairwise Ranking Evaluation",
        "status": "completed",
        "algorithm": "XGBoost XGBRanker",
        "objective": "rank:pairwise",
        "model_loaded": True,
        "evaluation_records": int(len(merged)),
        "ranking_groups": group_count,
        "group_sizes": {
            str(k): int(v) for k, v in group_sizes.items()
        },
        "relevance_distribution": {
            str(k): int(v)
            for k, v in label_distribution.items()
        },
        "group_metrics": group_results,
        "overall_descriptive_metrics": overall_metrics,
        "validation_type": "in-sample descriptive evaluation",
        "independent_validation_performed": False,
        "clinical_ground_truth_available": False,
        "labels_are_clinically_validated": False,
        "interpretation": (
            "Metrics measure agreement between Stage 9 model rankings "
            "and weak evidence-derived relevance labels on the same "
            "records used for training. They are not independent "
            "validation and do not establish clinical performance."
        ),
        "output_directory": str(OUTPUT_DIR),
    }

    with open(
        OUTPUT_DIR / "evaluation_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4, default=str)

    print("\nSTAGE 10 COMPLETED")
    print("=" * 65)
    print(f"Evaluation records: {len(merged)}")
    print(f"Ranking groups: {group_count}")
    print("Independent validation: NOT PERFORMED")
    print("Clinical ground-truth labels: NOT AVAILABLE")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
