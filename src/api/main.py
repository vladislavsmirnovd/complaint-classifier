"""FastAPI service: POST /classify, POST /classify/batch, GET /health.

Backend chosen by env var MODEL_BACKEND: tfidf (default) or lora.
Run: uvicorn src.api.main:app --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.predictor import load_predictor
from src.api.schemas import (BatchRequest, BatchResponse, ClassifyRequest, ClassifyResponse,
                             HealthResponse)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = load_predictor()  # load once at start-up, not per request
    yield
    state.clear()


app = FastAPI(title="CFPB credit card complaint classifier", version="1.0.0", lifespan=lifespan)


def _classify(texts: list[str]) -> list[ClassifyResponse]:
    p = state["predictor"]
    return [ClassifyResponse(issue=label, probabilities={k: round(v, 4) for k, v in probs.items()},
                             model_version=p.model_version) for label, probs in p.predict(texts)]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    p = state.get("predictor")
    return HealthResponse(status="ok" if p else "loading", backend=getattr(p, "name", "-"),
                          model_version=getattr(p, "model_version", "-"))


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> ClassifyResponse:
    return _classify([req.text])[0]


@app.post("/classify/batch", response_model=BatchResponse)
def classify_batch(req: BatchRequest) -> BatchResponse:
    return BatchResponse(results=_classify(req.texts))
