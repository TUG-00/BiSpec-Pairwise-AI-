from fastapi import APIRouter, HTTPException

from backend.app.services.evidence_service import evidence_service


router = APIRouter(
    prefix="/api/v1",
    tags=["Biological Evidence"]
)


@router.get("/evidence/{cancer}/{target_1}/{target_2}")
def get_pair_evidence(
    cancer: str,
    target_1: str,
    target_2: str
):

    if target_1.strip().upper() == target_2.strip().upper():
        raise HTTPException(
            status_code=400,
            detail="Select two different target genes."
        )

    try:
        return evidence_service.get_pair_evidence(
            cancer,
            target_1,
            target_2
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )