import json
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
from xgboost import XGBRanker


ROOT = Path(__file__).resolve().parents[3]

MODEL_FILE = (
    ROOT
    / "results"
    / "ml_pipeline"
    / "stage9"
    / "xgboost_pairwise_model.json"
)

TRAINING_FILE = (
    ROOT
    / "results"
    / "ml_pipeline"
    / "stage9"
    / "training_data.csv"
)


class BSPAIModelService:

    def __init__(self):
        self.model = None
        self.feature_names = []
        self.lock = Lock()
        self.load_model()

    def load_model(self):

        if not MODEL_FILE.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_FILE}"
            )

        if not TRAINING_FILE.exists():
            raise FileNotFoundError(
                f"Training reference not found: {TRAINING_FILE}"
            )

        self.model = XGBRanker()
        self.model.load_model(str(MODEL_FILE))

        training_data = pd.read_csv(TRAINING_FILE)

        features = self.model.get_booster().feature_names

        if not features:
            raise ValueError(
                "Model does not contain feature names. "
                "Cannot safely initialize inference."
            )

        self.feature_names = list(features)

        missing = [
            feature
            for feature in self.feature_names
            if feature not in training_data.columns
        ]

        if missing:
            raise ValueError(
                f"Model features missing from training data: {missing}"
            )

    def predict(self, records):

        if not records:
            raise ValueError("No candidate pairs supplied.")

        dataframe = pd.DataFrame(records)

        required_metadata = ["cancer", "pair_id"]

        missing_metadata = [
            column
            for column in required_metadata
            if column not in dataframe.columns
        ]

        if missing_metadata:
            raise ValueError(
                f"Missing metadata columns: {missing_metadata}"
            )

        if dataframe.duplicated(
            subset=["cancer", "pair_id"]
        ).any():
            raise ValueError(
                "Duplicate cancer-specific target pairs found."
            )

        missing_features = [
            feature
            for feature in self.feature_names
            if feature not in dataframe.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing model features: {missing_features}"
            )

        X = dataframe[self.feature_names].copy()

        for feature in self.feature_names:
            X[feature] = pd.to_numeric(
                X[feature],
                errors="coerce"
            )

        X = X.replace([np.inf, -np.inf], np.nan)

        all_missing = [
            feature
            for feature in self.feature_names
            if X[feature].isna().all()
        ]

        if all_missing:
            raise ValueError(
                f"Entire features are missing: {all_missing}"
            )

        with self.lock:
            scores = self.model.predict(X)

        if not np.isfinite(scores).all():
            raise ValueError(
                "Model generated invalid prediction scores."
            )

        dataframe["xgboost_score"] = scores

        dataframe = dataframe.sort_values(
            ["cancer", "xgboost_score"],
            ascending=[True, False],
            kind="mergesort"
        ).copy()

        dataframe["xgboost_rank"] = (
            dataframe.groupby("cancer")["xgboost_score"]
            .rank(method="first", ascending=False)
            .astype(int)
        )

        dataframe["ranking_algorithm"] = (
            "XGBoost XGBRanker rank:pairwise"
        )

        dataframe["interpretation"] = (
            "Relative model ranking score; not a probability "
            "of clinical efficacy or safety."
        )

        return dataframe.to_dict(orient="records")


# Load the trained model once when the service starts.
model_service = BSPAIModelService()