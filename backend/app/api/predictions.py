from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.services.model_service import model_service


router = APIRouter(
    prefix="/api/v1",
    tags=["Predictions"]
)


class PredictionRequest(BaseModel):
    cancer: str = Field(..., min_length=1)
    pair_id: str = Field(..., min_length=1)

    features: dict[str, Any]


class PredictionResponse(BaseModel):
    cancer: str
    pair_id: str
    xgboost_score: float
    xgboost_rank: int
    ranking_algorithm: str
    interpretation: str


@router.post(
    "/predict",
    response_model=list[PredictionResponse]
)
def predict_target_pairs(
    requests: list[PredictionRequest]
):

    if not requests:
        raise HTTPException(
            status_code=400,
            detail="At least one candidate pair is required."
        )

    records = []

    for request in requests:
        record = {
            "cancer": request.cancer,
            "pair_id": request.pair_id,
            **request.features
        }
        records.append(record)

    try:
        predictions = model_service.predict(records)

        return [
            PredictionResponse(
                cancer=item["cancer"],
                pair_id=item["pair_id"],
                xgboost_score=float(item["xgboost_score"]),
                xgboost_rank=int(item["xgboost_rank"]),
                ranking_algorithm=item["ranking_algorithm"],
                interpretation=item["interpretation"]
            )
            for item in predictions
        ]

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {error}"
        )