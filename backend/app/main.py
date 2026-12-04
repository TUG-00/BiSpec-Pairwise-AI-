from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.api.targets import router as targets_router
from backend.app.api.evidence import router as evidence_router
from backend.app.api.interpretation import router as interpretation_router
from backend.app.api.predictions import router as prediction_router
from backend.app.api.cancers import router as cancer_router
from backend.app.api.comparison import router as comparison_router


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="BiSpec Pairwise AI API",
    description=(
        "Cancer-specific bispecific antibody "
        "target-pair ranking and comparison platform."
    ),
    version="1.0.0",
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# REGISTER API ROUTERS
# --------------------------------------------------

app.include_router(prediction_router)
app.include_router(cancer_router)
app.include_router(comparison_router)
app.include_router(targets_router)
app.include_router(evidence_router)
app.include_router(interpretation_router)


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------
# API INFORMATION
# --------------------------------------------------

@app.get("/api/v1")
def api_information():
    return {
        "project": "BiSpec Pairwise AI",
        "version": "v1",
        "available_cancers": [
            "liver",
            "breast",
            "colorectal",
        ],
        "endpoints": [
            "/health",
            "/api/v1",
            "/api/v1/predict",
            "/api/v1/cancers",
            "/api/v1/cancers/{cancer}/summary",
            "/api/v1/cancers/{cancer}/pairs",
            "/api/v1/cancers/{cancer}/top20",
            "/api/v1/cancers/{cancer}/pairs/{pair_id}",
            "/api/v1/cancers/{cancer}/random-pairs",
            "/api/v1/cancers/{cancer}/compare",
            "/docs",
        ],
    }


# --------------------------------------------------
# SERVE REACT FRONTEND
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

if FRONTEND_DIST.exists():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIST), html=True),
        name="frontend",
    )