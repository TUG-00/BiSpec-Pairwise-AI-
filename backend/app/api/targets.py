from fastapi import APIRouter, HTTPException

from backend.app.services.ranking_service import ranking_service


router = APIRouter(
    prefix="/api/v1",
    tags=["Targets"]
)


@router.get("/targets")
def get_targets(cancer: str = None):

    try:
        data = ranking_service.data.copy()

        if cancer:
            cancer = cancer.strip().lower()

            data = data[
                data["_inference_group"] == cancer
            ]

            if data.empty:
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown cancer type: {cancer}"
                )

        genes = set()

        for pair_id in data["pair_id"].dropna():

            parts = str(pair_id).split("__")

            if len(parts) == 2:
                genes.update(parts)

        sorted_genes = sorted(genes)

        return {
            "cancer": cancer or "all",
            "total_targets": len(sorted_genes),
            "targets": sorted_genes
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )