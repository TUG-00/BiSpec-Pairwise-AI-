from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.services.ranking_service import ranking_service


router = APIRouter(
    prefix="/api/v1",
    tags=["Pair Comparison"]
)


class ComparisonRequest(BaseModel):
    cancer: str = Field(..., examples=["breast"])
    target_1: str = Field(..., examples=["CD276"])
    target_2: str = Field(..., examples=["EPCAM"])


@router.post("/compare")
def compare_targets(request: ComparisonRequest):

    cancer = request.cancer.strip().lower()
    target_1 = request.target_1.strip().upper()
    target_2 = request.target_2.strip().upper()

    if not target_1 or not target_2:
        raise HTTPException(
            status_code=400,
            detail="Both target genes are required."
        )

    if target_1 == target_2:
        raise HTTPException(
            status_code=400,
            detail="Please select two different target genes."
        )

    pair_id = "__".join(sorted([target_1, target_2]))

    try:
        result = ranking_service.get_pair_details(
            cancer,
            pair_id
        )

        return {
            "status": "success",
            "cancer": cancer,
            "target_1": target_1,
            "target_2": target_2,
            "pair_id": pair_id,
            "xgboost_score": result["xgboost_score"],
            "rank": result["rank"],
            "total_pairs": len(
                ranking_service.get_all_pairs(cancer)
            ),
            "percentile": result["percentile"],
            "score_note": result["score_note"],
            "rank_note": result["rank_note"],
            "percentile_note": result["percentile_note"],
            "pair_details": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )