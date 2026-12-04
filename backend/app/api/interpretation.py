from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.app.services.gpt_service import interpret_pair

router = APIRouter(
    prefix="/api/v1/interpret",
    tags=["GPT Interpretation"]
)


class InterpretationRequest(BaseModel):
    cancer: str
    target_a: str
    target_b: str


@router.post("/")
def generate_interpretation(request: InterpretationRequest):

    try:
        result = interpret_pair(
            request.cancer,
            request.target_a,
            request.target_b
        )

        return result

    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error))

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))