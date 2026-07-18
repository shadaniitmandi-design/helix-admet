from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .model_service import ADMETService, EXAMPLES, InvalidSmiles, get_metrics


class PredictRequest(BaseModel):
    smiles: str = Field(..., min_length=1, max_length=300)


app = FastAPI(
    title="HelixADMET API",
    description="SMILES-to-ADMET inference API backed by trained Morgan fingerprint models.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = ADMETService()


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "model_status": service.status}


@app.get("/api/examples")
def examples() -> dict:
    return {"examples": EXAMPLES}


@app.get("/api/metrics")
def metrics() -> dict:
    payload = get_metrics()
    payload["model_status"] = service.status
    return payload


@app.post("/api/predict")
def predict(request: PredictRequest) -> dict:
    try:
        return service.predict(request.smiles)
    except InvalidSmiles as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
