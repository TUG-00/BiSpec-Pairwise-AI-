# BiSpec Pairwise AI — Frontend

React + Vite frontend for the existing FastAPI backend.

## Run locally (Windows PowerShell)

1. Extract this folder into your existing project so the structure is `D:\bspai\frontend`.
2. Start the backend in a separate terminal:
   `cd D:\bspai`
   `.\.venv\Scripts\Activate.ps1`
   `uvicorn backend.app.main:app --reload`
3. Start the frontend:
   `cd D:\bspai\frontend`
   `npm install`
   `Copy-Item .env.example .env`
   `npm run dev`
4. Open the local URL Vite prints (normally http://localhost:5173).

The frontend expects the API at `http://127.0.0.1:8000/api/v1` by default. Change `VITE_API_BASE_URL` in `.env` if needed.

## Current metric behaviour
- Shows the existing model rank and percentile; never displays the raw XGBoost score.
- The 0–5 normal-tissue evidence index, target activity category, and composite score remain explicitly Pending until defensible calculations are implemented and exposed by the backend. No placeholder values are fabricated.
- Same-target pairs and identical comparison candidates are rejected in the interface; the backend remains authoritative.
- Targets not present in the cancer's evaluated pair set cannot receive a rank.

## Notes
This is a frontend starter integrated with the API routes documented in the project context. If your backend returns a different response wrapper, update the small response-normalisation helpers in `src/api.js` and `src/App.jsx`.
