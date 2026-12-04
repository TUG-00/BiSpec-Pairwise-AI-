# BiSpec Pairwise AI

Cancer-specific bispecific antibody target-pair ranking platform.

## Installation

Python 3.12.10 is recommended.

    pip install -r requirements.txt

## Run locally

    uvicorn backend.app.main:app --reload

## API documentation

    http://127.0.0.1:8000/docs

## Health endpoint

    http://127.0.0.1:8000/health

## Deployment

Configured for Render using render.yaml.

The trained XGBoost model and Stage 13 inference rankings are required.

## Scientific limitations

Model scores are relative ranking scores, not probabilities of clinical efficacy or safety. Independent clinical validation has not been established.
