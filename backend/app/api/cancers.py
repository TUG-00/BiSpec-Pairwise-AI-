from fastapi import APIRouter, HTTPException

from backend.app.services.ranking_service import (
    ranking_service
)


router = APIRouter(
    prefix="/api/v1/cancers",
    tags=["Cancer Exploration"]
)


@router.get("")
def list_cancers():

    return {
        "total_cancers": len(
            ranking_service.get_cancers()
        ),
        "cancers": ranking_service.get_cancers()
    }


@router.get("/{cancer}/summary")
def cancer_summary(cancer: str):

    try:
        return ranking_service.get_cancer_summary(
            cancer
        )

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )


@router.get("/{cancer}/pairs")
def all_cancer_pairs(cancer: str):

    try:
        pairs = ranking_service.get_all_pairs(
            cancer
        )

        return {
            "cancer": cancer,
            "total_pairs": len(pairs),
            "pairs": pairs
        }

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )


@router.get("/{cancer}/top20")
def cancer_top20(cancer: str):

    try:
        pairs = ranking_service.get_top20(
            cancer
        )

        return {
            "cancer": cancer,
            "total_pairs": len(pairs),
            "top20": pairs
        }

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )


@router.get("/{cancer}/pairs/{pair_id}")
def pair_details(
    cancer: str,
    pair_id: str
):

    try:
        return ranking_service.get_pair_details(
            cancer,
            pair_id
        )

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )